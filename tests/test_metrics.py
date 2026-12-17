from rag_eval import metrics

CONTEXTS = ["Acme revenue grew 18 percent to 4.2 billion dollars in 2025."]


def test_faithfulness_supported_claim():
    assert metrics.faithfulness(
        "Acme revenue grew 18 percent in 2025.", CONTEXTS) == 1.0


def test_faithfulness_hallucinated_claim():
    score = metrics.faithfulness(
        "Acme declared a huge dividend and bought a rival bank.", CONTEXTS)
    assert score == 0.0


def test_answer_relevance_on_topic_beats_off_topic():
    on = metrics.answer_relevance(
        "What was revenue growth?", "Revenue growth was 18 percent.")
    off = metrics.answer_relevance(
        "What was revenue growth?", "The weather is warm in spring.")
    assert on > off


def test_context_precision_and_recall():
    contexts = CONTEXTS + ["The cafeteria menu changes every Friday."]
    reference = "Revenue grew 18 percent to 4.2 billion dollars."
    assert metrics.context_precision(contexts, reference) == 0.5
    assert metrics.context_recall(contexts, reference) > 0.8


def test_citation_accuracy_fabricated_id():
    by_id = {"ctx-1": CONTEXTS[0]}
    assert metrics.citation_accuracy(
        "Revenue grew 18 percent [ctx-99].", by_id) == 0.0


def test_citation_accuracy_supported_and_no_citations():
    by_id = {"ctx-1": CONTEXTS[0]}
    assert metrics.citation_accuracy(
        "Acme revenue grew 18 percent to 4.2 billion dollars [ctx-1].",
        by_id) == 1.0
    assert metrics.citation_accuracy("No citations here.", by_id) == 1.0
