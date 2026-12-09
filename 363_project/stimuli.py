"""Generate matched sentences by varying the number of the subject and the nearby noun."""

from pathlib import Path

import pandas as pd

# Every inflected noun must occupy exactly one WordPiece. Attractors and subjects
# are disjoint across splits. Each (preposition phrase, predicate) is unique.
DESIGNS = {
    "dev": (
        "key coin pen ring chain book map cup plate bowl lamp clock coat shirt bag box bottle glass shell stone".split(),
        "cabinet table wall door window".split(),
        [("near", "missing"), ("behind", "old"), ("beside", "clean"), ("beneath", "visible"),
         ("beyond", "new"), ("next to", "damaged"), ("in front of", "dirty"),
         ("close to", "heavy"), ("on top of", "wet"), ("across from", "broken")],
    ),
    "test": (
        "rope cable ball bat bell drum mirror picture card ticket brush shoe boot hat flag sign blanket pillow towel jacket".split(),
        "gate bridge fence tower tree".split(),
        [("by", "old"), ("under", "missing"), ("above", "visible"), ("outside", "dirty"),
         ("past", "clean"), ("right beside", "broken"), ("just behind", "damaged"),
         ("far from", "new"), ("to the left of", "wet"), ("to the right of", "heavy")],
    ),
}
PLURALS = {"box": "boxes", "glass": "glasses", "brush": "brushes"}


def noun_form(noun, plural):
    if plural:
        return PLURALS.get(noun, noun + "s")
    return noun


def generate():
    """Return one row per sentence, keeping all four versions of each noun pair together."""
    rows = []
    for split, (subjects, attractors, frames) in DESIGNS.items():
        assert len(set(subjects)) == 20 and len(set(attractors)) == 5
        for frame_id, (phrase, predicate) in enumerate(frames):
            for attractor_id, attractor in enumerate(attractors):
                # A cyclic assignment gives 100 distinct noun pairs in each split.
                group = (frame_id + attractor_id) % 10
                for variant in range(2):
                    subject = subjects[2 * group + variant]
                    for subject_number in range(2):
                        for attractor_number in range(2):
                            noun = noun_form(subject, subject_number)
                            nearby_noun = noun_form(attractor, attractor_number)
                            sentence = f"The {noun} {phrase} the {nearby_noun} [MASK] {predicate}."
                            rows.append(dict(
                                split=split,
                                frame=frame_id,
                                phrase=phrase,
                                predicate=predicate,
                                distance="short" if len(phrase.split()) == 1 else "long",
                                set_id=f"{split}-{frame_id:02}-{attractor_id}-{variant}",
                                subgroup=attractor_id,
                                variant=variant,
                                subject=subject,
                                attractor=attractor,
                                subject_number=subject_number,
                                attractor_number=attractor_number,
                                condition="match" if subject_number == attractor_number else "conflict",
                                target="are" if subject_number else "is",
                                noun_token=noun,
                                attractor_token=nearby_noun,
                                sentence=sentence,
                            ))
    data = pd.DataFrame(rows)
    assert len(data) == data.sentence.nunique() == 800
    for _, part in data.groupby("split"):
        assert len(part[["subject", "attractor"]].drop_duplicates()) == 100
    return data


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    generate().to_csv("results/stimuli.csv", index=False)

