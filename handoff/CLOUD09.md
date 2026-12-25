# Notebook 09 · Ubuntu CPU worker for the project owner

OpenAI Codex assisted with the scripts, tests and this guide. The Mac remains the authoritative ledger. The extra machine handles a single specified month at a time, with both solvers and all three starts. It cannot open the 2023 market test through this runner. The control repeats a single development date outside the experiment. Keep the key to the full archive on the Mac.

## Choose the server

Use a dedicated **Ubuntu Server 24.04 LTS x86_64** machine. A starting configuration is 8–16 virtual CPUs, 16–32 GiB RAM and 30 GiB private SSD. A GPU is unnecessary for these Heston engines. The first dated pilot uses two workers. Start a full month at four workers, then consider eight after checking CPU, available RAM and observed throughput. Each worker uses one BLAS thread. No code provisions instances or commits spending.

Use a dedicated non-root account, SSH public-key login and a verified SSH host key. Restrict inbound SSH to your IP at the cloud firewall. Never send a private SSH key, account password, GitHub token or the archive key. Use only a machine and location covered by the project and market permissions. The runner transfers processed fit/score tables and supporting manifests by SSH. Keep the server home private and out of cloud sync. The public workflow uses generated fixtures only.

## First login

Install the public half of your SSH key when creating the instance. In the Mac's ~/.ssh/config use a unique alias. Replace the example address, user and identity path. Confirm the fingerprint through an independent trusted channel before accepting the host key.

```text
Host spx09
    HostName 192.0.2.10
    User ubuntu
    IdentityFile ~/.ssh/id_ed25519_spx09
    IdentitiesOnly yes
    ForwardAgent no
```

Connect once with `ssh spx09`. From the Ubuntu shell:

```bash
sudo apt-get update
sudo apt-get install -y git python3.12-venv build-essential clang gnupg tmux
exit
```

On the Mac go to the existing project root, in the same Python environment as the active workers. Keep the same clean revision on both computers through return. The code clone uses only main. The large encrypted branch is never requested. No SSH command submits jobs before the control step.

```bash
bash handoff/cloud09.sh plan
bash handoff/cloud09.sh init
bash handoff/cloud09.sh control
bash handoff/cloud09.sh approve
```

**Handling a failure.** Stop at the first failed command. If control reports a broken SSH connection, check the private comparison directory and logs on the host before retrying. No approval is granted for a partial pair. A new machine requires a fresh control, isolated from old machine metadata. Preserve evidence of any failed comparison. Do not loosen thresholds after looking at scores.

The control uses 4 January 2010 with its original fit and disjoint score roles. Both engines must reproduce the Mac reference independently. All three starts must converge, select the same winner, match initial vectors and stay within 0.0001 absolute per physical coordinate, 0.000001 index point of loss and the 06 price tolerance for every held-out prediction. These are conservative engineering gates, not statistical tests. The two machines may differ in numerical round-off. Keep a record of the compiler and library versions. The score does not choose solver parameters.

## First private month

```bash
bash handoff/cloud09.sh send 202212
bash handoff/cloud09.sh pilot 202212
bash handoff/cloud09.sh status 202212
```

The initial pilot processes only the last eligible session with both engines. Read the logs until both fits are present and the pilot exits successfully. The maximum pilot time is 90 minutes. Then explicitly start the full assigned month. Do not launch a second PC or a full ledger on this workspace.

```bash
bash handoff/cloud09.sh run 202212 4
bash handoff/cloud09.sh status 202212
```

The job runs under tmux on the server and survives SSH disconnection. A six-hour limit bounds each invocation. It does not shut down the machine. Relaunch the same month after a timeout to reuse completed receipts. If a job fails, inspect the log before retrying. The Mac can continue independently. No month is automatically added. Measure actual elapsed time and peak memory before assigning further work. A wall-clock comparison across different machines or different dates does not establish H2.

## Accept a return

After the remote runner has finished the entire month, run on the Mac:

```bash
bash handoff/cloud09.sh get 202212
bash handoff/cloud09.sh merge 202212
./python.sh handoff/checkpoint.py status
```

The first command downloads and validates the complete month privately. The second rechecks it and publishes only new receipts to the Mac ledger. Checks include the assigned calendar, both engines, the three starts, evaluation budgets, identity, score denominators, file hashes, solver code and host profile. Missing and failed dates stay in their denominators. Even a partial interrupted import can be repeated without overwriting a different result. Each active Mac partition needs two intervening outstanding months. Review unresolved issues before approving the next month. The historical runner queues its dates one month at a time. It skips previously imported months when it reaches them.

After December, go backwards one non-overlapping month at a time (202211, 202210, ...). Confirm there is enough distance from all four Mac workers. Stop when the queues get close. Keep controls and hardware labels separate. Return evidence stays under private/cloud09/return-YYYYMM on the Mac; timings must be analysed separately. This procedure does not mark sensitivity checks, validation or any later stage complete.

## Cost and cleanup

While a detached process can finish without the Mac, private return and merge still require the server and the original Mac. Check the cloud console, set spending alerts and record the start time. Use a dedicated disposable instance. After all returned months have been validated and privately backed up, remove the instance and any chargeable disks, IPs and snapshots from the provider console as appropriate. Verify resource inventory and billing. Terminating a shell or timing out a batch does not release a cloud resource.

## Public preparation tests

The Ubuntu workflow exercises a clean checkout without market files or keys. It verifies published notebook outputs, compiles the C++ integrand, checks a synthetic call and put, runs the notebook 10 preparation check, and tests the handoff gates. Its result does not certify licensed computations or a specific Infomaniak virtual CPU. The real Linux numerical comparison requires the authorised server above.
