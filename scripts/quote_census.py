"""Build private quote evidence in a fresh process. OpenAI Codex assisted."""
from spxv2.market_audit import audit_quotes, audit_examples

if __name__ == '__main__':
    proof = audit_quotes(rebuild=True)
    print('Released-month side slots', proof['raw'])
    print('Retained',proof['retained'])
    print('Independent arithmetic',audit_examples())
