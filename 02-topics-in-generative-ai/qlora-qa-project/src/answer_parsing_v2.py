"""Extract explicit final markers; never guess an answer from intermediate numbers."""
import re


def parse_final(raw, task):
    text = raw.strip()
    if task == 'rag':
        return text
    # Chat models sometimes bold the marker or the answer. Remove paired edge
    # Markdown characters only after locating an explicit final-answer marker.
    lines = re.findall(r'(?im)\bFINAL(?:\s+ANSWER)?\s*[*`]*\s*:\s*([^\n]+)', text)
    if lines:
        answer = lines[-1].strip().strip('*`').strip()
        return answer.rstrip('.')
    return text
