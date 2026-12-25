"""Private completion-driven data-parallel queue. OpenAI Codex assisted."""
from pathlib import Path
import sys,os,fcntl,time,json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from contextlib import ExitStack
from collections import Counter
import hashlib
sys.path.insert(0,str(Path.cwd()/'handoff'))
import cloud09 as c
from cloud09 import split,cal,check
PLAN={'spx09':(16,['202205','202203']),'spx09b':(16,['202204','202202']),
      'spx09c':(4,['202201']),'spx09d':(4,['202112'])}
ORIGINAL={'spx09':['202212','202211','202206'],'spx09b':['202210','202209'],'spx09c':['202208'],'spx09d':['202207']}


def inventory():
    allmonths=[m for host in PLAN for m in ORIGINAL[host]+PLAN[host][1]]
    check(len(allmonths)==len(set(allmonths)) and set(allmonths)==set(split.months('202112','202212')),
          'Repeated or missing month')
    return allmonths


def ticks():
    # Count only legacy processes running the older, isolated calendars.
    result={}
    dirs={Path.home()/'spx09-study',Path.home()/'spx09-second'}
    for file in Path('/proc').glob('[0-9]*/comm'):
        try:
            if not file.read_text().strip().startswith('python'): continue
            if (file.parent/'cwd').resolve() not in dirs: continue
            stat=(file.parent/'stat').read_text().split(') ',1)[1].split()
            result[file.parent.name]=int(stat[11])+int(stat[12])
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    return result


def occupied():
    before=ticks()
    time.sleep(.7)
    after=ticks()
    rate=os.sysconf('SC_CLK_TCK')
    return sum(pid not in before or v-before[pid]>.20*rate for pid,v in after.items())


def next_jobs(by_month,done):
    # Keep the control day isolated. A slow pilot never blocks another approved month.
    pilot=[]
    ready=[]
    for month,jobs in by_month.items():
        probe=[(e,row.d) for e,row in jobs if row.fit_ready][:2]
        check(len(probe)==2 and len({d for e,d in probe})==1,'Pilot needs a matched pair')
        waiting=not all(x in done for x in probe)
        for e,row in jobs:
            k=(e,row.d)
            if k in done:continue
            if waiting:
                if k in probe:pilot.append((month,e,row,True))
            else:
                ready.append((month,e,row,False))
    # Cost proxy uses only the solver, fit counts and prior month timings.
    # No score or target is used to change eligibility or to choose a result.
    def rank(item):
        m,e,r,_=item
        return (r.retained_fit*(4 if e=='scalar' else 1),m,r.d)
    return pilot+sorted(ready,key=rank,reverse=True)


def accept(engine,row,proof,inputs,probe):
    path=split.valid_path(split.receipt(engine,row.d))
    r=cal.load(path)
    split.validate(r,engine,row,proof,inputs)
    if probe:
        check(r['params'] is not None and r['score']['status']=='priced','Pilot needs review')
    return r['status']


def start(host):
    inventory()
    ceiling,months=PLAN[host]
    check(Path.cwd().name=='spx09-pool','Run from a dedicated queue checkout')
    check(sys.platform.startswith('linux') and os.cpu_count()>=ceiling,'Wrong resource limit')
    grant=json.loads(split.valid_path(c.HOME/'approval.json').read_text())
    c.COMPILER_DIR.mkdir(exist_ok=True,parents=True,mode=0o700)
    check(c.context()==grant['host'] and grant['date']==c.DAY,'Machine drift')
    days=None
    by_month={}
    hashes={}
    done=set()
    for m in months:
        c.check_month(m)
        for repo in (Path.home()/'spx09-study',Path.home()/'spx09-second'):
            check(not any((repo/'runs/calibration').glob('*/[sg]*/'+m[:4]+'-'+m[4:]+'-*.json.gz')),
                  'Overlap with original calendar')
        check(split.setup(c.HOME/m)==[m] and cal.signature()==grant['proof'],'Month proof')
        if days is None:
            days=split.schedule()
        by_month[m]=split.tasks(days,[m])
        hashes[m]=c.engine_inputs(m)
        for e,r in by_month[m]:
            if split.receipt(e,r.d).exists():
                accept(e,r,grant['proof'],hashes[m],r.d==next(z.d for _,z in by_month[m] if z.fit_ready))
                done.add((e,r.d))
    expected=sum(len(v) for v in by_month.values())
    ids={(e,r.d) for jobs in by_month.values() for e,r in jobs}
    check(len(ids)==expected and expected>0,'Duplicate or empty tasks')
    sent=set()
    print('Queue',host,months,expected,'saved',len(done),flush=True)
    active={}
    limit=min(8,ceiling)
    with ExitStack() as scopes:
        pools=[scopes.enter_context(ProcessPoolExecutor(max_workers=limit,mp_context=mp.get_context('spawn')))
               for _ in range(ceiling//limit)]
        while len(done)<expected:
            pending=[job for job in next_jobs(by_month,done) if (job[1],job[2].d) not in active.values()]
            if pending:
                idle=max(0,ceiling-occupied()-len(active))
                for m,e,r,pilot in pending[:idle]:
                    lane_counts=Counter(v[1] for v in in_flight.values())
                    lane=min(range(len(pools)),key=lambda i:lane_counts[i])
                    check(lane_counts[lane]<limit and not split.receipt(e,r.d).exists(),'In-flight collision')
                    future=pools[lane].submit(split.solve,(e,r))
                    active[future]=(e,r.d)
                    in_flight[future]=(m,lane,e,r,pilot,time.monotonic())
            if not active:
                time.sleep(5)
                continue
            finished,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
            for f in finished:
                m,lane,e,r,pilot,t0=in_flight.pop(f)
                check(f.result()[:2]==(r.d,e),'Unexpected worker identity')
                status=accept(e,r,grant['proof'],hashes[m],pilot)
                done.add(active.pop(f))
                print(len(done),'/',expected,r.d,e,status,round(time.monotonic()-t0,2),'s',flush=True)
            for m,jobs in by_month.items():
                if m in sent or not all((e,r.d) in done for e,r in jobs):continue
                target=c.HOME/('return-'+m)
                if not target.exists():
                    split.collect(m,target)
                info=dict(host=grant['host'],month=m,workers=ceiling,sha256=c.digest(target/'return.json'),
                         queue=digest_self(),sequence='month-pilot-then-longest-fit-first',legacy=ORIGINAL[host])
                if not (target/'machine.json').exists():
                    c.private_write(target/'machine.json',info)
                else:
                    check(json.loads((target/'machine.json').read_text())==info,'Old return identity')
                sent.add(m)
                print('Verified complete',m,flush=True)
    check(done==ids,'Outstanding work')


def digest_self():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


in_flight={}
if __name__=='__main__':
    os.umask(0o077)
    check(len(sys.argv)==2 and sys.argv[1] in PLAN,'Dedicated host only')
    cal.BASE.mkdir(mode=0o700,exist_ok=True,parents=True)
    with (cal.BASE/'split09.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start(sys.argv[1])
