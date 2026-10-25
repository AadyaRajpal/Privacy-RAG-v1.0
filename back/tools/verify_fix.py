#!/usr/bin/env python
"""Verify the fixes to graph_evaluators.py"""

with open('app/eval/graph_evaluators.py', 'r') as f:
    content = f.read()

checks = []

# Check 1: No old pattern
if 'state = vars(final_state)' in content:
    checks.append('FAIL: Old pattern "state = vars(final_state)" still exists')
else:
    checks.append('PASS: Old pattern removed')

# Check 2: _check_query_state uses getattr for blocked
if 'blocked = getattr(final_state, "blocked", False)' in content:
    checks.append('PASS: _check_query_state blocked uses getattr')
else:
    checks.append('FAIL: _check_query_state blocked missing')

# Check 3: _check_query_state uses getattr for citations
if 'citations = getattr(final_state, "citations", [])' in content:
    checks.append('PASS: _check_query_state citations uses getattr')
else:
    checks.append('FAIL: _check_query_state citations missing')

# Check 4: _check_query_state uses getattr for eval_scores
if 'eval_scores = getattr(final_state, "eval_scores", None)' in content:
    checks.append('PASS: _check_query_state eval_scores uses getattr')
else:
    checks.append('FAIL: _check_query_state eval_scores missing')

# Check 5: _check_query_state uses getattr for retrieved_chunks
if 'retrieved_chunks' in content and 'getattr(final_state, "retrieved_chunks", None)' in content:
    checks.append('PASS: _check_query_state retrieved_chunks uses getattr')
else:
    checks.append('FAIL: _check_query_state retrieved_chunks missing')

# Check 6: _check_ingestion_state uses getattr for document_id
if 'document_id = getattr(final_state, "document_id", None)' in content:
    checks.append('PASS: _check_ingestion_state document_id uses getattr')
else:
    checks.append('FAIL: _check_ingestion_state document_id missing')

# Check 7: _check_ingestion_state uses getattr for errors
if 'errors = getattr(final_state, "errors", [])' in content:
    checks.append('PASS: _check_ingestion_state errors uses getattr')
else:
    checks.append('FAIL: _check_ingestion_state errors missing')

# Check 8: _check_lint_state uses getattr for report
if 'report = getattr(final_state, "report", None)' in content:
    checks.append('PASS: _check_lint_state report uses getattr')
else:
    checks.append('FAIL: _check_lint_state report missing')

# Check 9: Syntax - @staticmethod is on its own line
syntax_ok = True
for i, line in enumerate(content.split('\n')):
    if 'return checks    @staticmethod' in line:
        syntax_ok = False
        checks.append(f'FAIL: Syntax error on line {i+1}: "return checks    @staticmethod"')

if syntax_ok:
    checks.append('PASS: No syntax errors with @staticmethod')

print('=== Verification Results ===')
for c in checks:
    print(c)

print(f'\nTotal: {len(checks)} checks')
passed = sum(1 for c in checks if c.startswith('PASS'))
failed = sum(1 for c in checks if c.startswith('FAIL'))
print(f'Passed: {passed}/{len(checks)}')
print(f'Failed: {failed}/{len(checks)}')

if failed > 0:
    exit(1)
else:
    exit(0)