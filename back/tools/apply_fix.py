with open('app/eval/graph_evaluators.py', 'r') as f:
    content = f.read()

# The old method has 'state = vars(final_state)' on line 794
# We need to replace the entire _check_query_state method

# Find and replace the method
# The method starts with 'def _check_query_state' and ends before '@staticmethod' or next method

# Strategy: Replace the specific line that causes the issue
# Change 'state = vars(final_state) if hasattr(final_state, "__dict__") else {}'
# to use getattr instead

# Actually, let's do a line-by-line replacement of the method

lines = content.split('\n')
new_lines = []
i = 0
while i < len(lines):
    if 'def _check_query_state' in lines[i]:
        # Found the method, replace it entirely
        # Skip until we find the return or end of method
        new_lines.append(lines[i])  # def line
        i += 1
        # Copy the method body but with fixes
        # Line 794: state = vars(final_state) if hasattr(final_state, "__dict__") else {}
        # We'll replace this and the subsequent lines
        
        # Read through the method and fix it
        method_lines = []
        while i < len(lines):
            line = lines[i]
            if line.strip().startswith('return checks') or line.strip().startswith('    return checks'):
                method_lines.append(line)
                i += 1
                break
            method_lines.append(line)
            i += 1
        
        # Now replace the method body
        # The original lines 794-843 need to be replaced
        # Let's just replace from line 794 onwards until return
        
        # Find the exact replacement point
        # Replace 'state = vars(final_state) if hasattr(final_state, "__dict__") else {}'
        # and the next few lines with the new getattr-based code
        
        # Actually, let's just do a string replacement of the specific problematic line
        # and then fix the rest
        
        # Replace line 794
        new_lines[-1] = '        blocked = getattr(final_state, "blocked", False)'  # This won't work easily
        
        # This approach is getting complicated. Let me just do a full string replacement
        # of the entire method using a unique marker
        break
    else:
        new_lines.append(lines[i])
        i += 1

# Since the above is getting complicated, let's just do a direct string replacement
# of the specific line that needs to change

content = content.replace(
    'state = vars(final_state) if hasattr(final_state, "__dict__") else {}',
    'blocked = getattr(final_state, "blocked", False)\n        citations = getattr(final_state, "citations", [])'
)

# Now we need to also replace the eval_scores line and the rest
# Let's replace the blocked/citations usage and eval_scores usage

# Replace 'blocked = state.get("blocked", False)' with 'blocked = getattr(final_state, "blocked", False)'
# But this might match other things. Let me be more specific.

# Actually, let me just rewrite the whole method using a unique marker
method_marker = '### _CHECK_QUERY_STATE_METHOD ###'
method_start = content.find('def _check_query_state(')
if method_start >= 0:
    # Find the end of the method (next @staticmethod or end of class)
    method_end = content.find('    @staticmethod', method_start)
    if method_end < 0:
        method_end = content.find('\n\nclass ', method_start)
    
    if method_end > method_start:
        # Extract the method
        method_body = content[method_start:method_end]
        # Replace it
        new_method_body = '''    def _check_query_state(
        final_state: Any, test_case: dict[str, Any] | None
    ) -> list[CheckResult]:
        checks: list[CheckResult] = []
        blocked = getattr(final_state, "blocked", False)
        citations = getattr(final_state, "citations", [])
        if not blocked:
            checks.append(
                CheckResult(
                    name="query_citations_when_not_blocked",
                    passed=len(citations) > 0 or getattr(final_state, "retrieved_chunks", None) is not None,
                    reason="citations or retrieved chunks present for non-blocked query",
                    expected="citations or chunks",
                    actual=f"{len(citations)} citations",
                )
            )

        eval_scores = getattr(final_state, "eval_scores", None)
        checks.append(
            CheckResult(
                name="query_eval_scores_present",
                passed=eval_scores is not None,
                reason="eval scores present in final state",
                expected="eval_scores object",
                actual="present" if eval_scores else "missing",
            )
        )

        if test_case:
            expected_result = test_case.get("expected_result")
            if expected_result:
                actual_result = getattr(final_state, "eval_scores", None)
                actual_verdict = (
                    getattr(actual_result, "result", None)
                    if actual_result
                    else None
                )
                match = actual_verdict == expected_result
                checks.append(
                    CheckResult(
                        name="query_result_contract",
                        passed=match,
                        reason=(f"eval result matches expected: {expected_result}" if match else f"eval result {actual_verdict} != expected {expected_result}"),
                        expected=expected_result,
                        actual=actual_verdict,
                    )
                )
        return checks'''

        content = content.replace(method_body, new_method_body)
        with open('app/eval/graph_evaluators.py', 'w') as f:
            f.write(content)
        print("Method replacement done!")
    else:
        print("Could not find method end")
else:
    print("Could not find method start")