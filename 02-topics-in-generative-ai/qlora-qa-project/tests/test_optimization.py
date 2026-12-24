from optimize_inference import Retrieval, messages, parse


def test_final_marker_handles_inline_and_preserves_rag():
    assert parse('Calculate 2 + 2. FINAL: 4', 'math') == '4'
    assert parse('FINAL: 3\nCorrection\nFINAL: 4', 'math') == '4'
    assert parse('Evidence FINAL: title', 'rag') == 'Evidence FINAL: title'
    assert parse('FINAL: [1, 2]', 'qa') == '[1, 2]'
    assert parse('Computation 40 + 5\n**FINAL: 45**', 'math') == '45'
    assert parse('**Final Answer:** 108', 'math') == '108'
    assert parse('FINAL: __init__', 'qa') == '__init__'
    assert parse('First number 2, then 4', 'math') == 'First number 2, then 4'


def test_retrieval_selects_only_training_rows_of_same_task():
    train = [
        dict(Sample_id=f'{task}_{i}', Task=task, Question=q, Context='', Answer='1')
        for task in ('qa','rag','math')
        for i,q in enumerate(['apples cost dollars', 'planets orbit sun', 'apples total cost'])
    ]
    retriever = Retrieval(train)
    query = dict(Sample_id='VAL_1', Task='math', Question='apples total cost', Context='')
    chosen = retriever.select(query, k=2)
    assert chosen[0]['Sample_id'] == 'math_2'
    assert all(r['Task'] == 'math' and r in train for r in chosen)
    assert query['Sample_id'] not in {r['Sample_id'] for r in chosen}


def test_taskaware_prompt_preserves_rag_evidence_and_math_reasoning():
    row = dict(Task='rag', Question='Who?', Context='[1] Alice won.')
    assert '[1] Alice won.' in messages(row, [], 'taskaware')[-1]['content']
    row['Task'] = 'math'
    assert 'step by step' in messages(row, [], 'taskaware')[0]['content']
