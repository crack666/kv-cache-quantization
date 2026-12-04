"""Hilfsfunktionen fuer global_mmlu_de_gen (lm-eval, --include_path)."""


def interleave_subjects(dataset):
    """Faecher reihum verzahnen: erste Frage jedes Fachs, dann die zweite, ...

    Deterministisch (Reihenfolge innerhalb eines Fachs bleibt die des Datensatzes),
    damit eine Grenze N bei jedem Lauf dieselben Fragen zieht und Laeufe sich
    gepaart je doc_id vergleichen lassen.
    """
    by_subject = {}
    for i, subject in enumerate(dataset["subject"]):
        by_subject.setdefault(subject, []).append(i)
    order = []
    depth = max(len(v) for v in by_subject.values())
    for k in range(depth):
        for subject in sorted(by_subject):
            idx = by_subject[subject]
            if k < len(idx):
                order.append(idx[k])
    return dataset.select(order)
