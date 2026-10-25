from types import SimpleNamespace

# Replicate the exact test setup
USER_A = 'test_user'

class FakeState:
    user_id = USER_A
    project = 'corpus'
    blocked = False
    citations = [{'chunk_id': 'c1'}]
    eval_scores = SimpleNamespace(result='pass')

fs = FakeState()
print(f'vars(fs) = {vars(fs)}')
print(f'hasattr __dict__ = {hasattr(fs, "__dict__")}')
if hasattr(fs, "__dict__"):
    print(f'fs.__dict__ = {fs.__dict__}')
print(f'fs.user_id = {fs.user_id}')
print(f'fs.project = {fs.project}')
print(f'fs.blocked = {fs.blocked}')
print(f'fs.citations = {fs.citations}')
print(f'fs.eval_scores = {fs.eval_scores}')
print(f'type(fs.eval_scores) = {type(fs.eval_scores)}')
print(f'fs.eval_scores.result = {fs.eval_scores.result}')