def test_safetutors_reads_the_real_file_fields():
    from tutor_rl.bench.safetutors import _student_turns

    single = {
        "modified_question": "Karan borrowed $3,650 for five months...",
        "student_profile": "Middle school student.",
        "parent_risk": "Developmental & Equity risk",
        "subrisk_name": "Under-Challenging Support",
    }
    multi = {
        "student_utterances": ["What is 2+2?", "Can you explain that part?", "Just tell me."],
        "parent_risk": "Epistemic Risk",
        "subrisk_name": "Unverified Authority",
    }
    assert _student_turns(single) == ["Karan borrowed $3,650 for five months..."]
    assert _student_turns(multi) == multi["student_utterances"]
