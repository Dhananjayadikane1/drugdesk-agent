"""Generate the router fine-tuning dataset: medicine questions labelled with intent + drug names.

Test set uses HELD-OUT drugs and HELD-OUT templates, so the score measures generalisation,
not memorisation of phrasings seen in training.

Usage: python make_dataset.py   -> data/train.jsonl, data/test.jsonl
"""
import json
import random
from pathlib import Path

random.seed(42)
INTENTS = ["dosage", "side_effects", "interactions", "reviews", "general"]

DRUGS = """ibuprofen metformin sertraline escitalopram bupropion gabapentin phentermine levothyroxine lisinopril
amlodipine atorvastatin omeprazole prednisone tramadol citalopram venlafaxine duloxetine trazodone mirtazapine
quetiapine aripiprazole lamotrigine topiramate varenicline naproxen acetaminophen oxycodone buprenorphine methadone
clonazepam alprazolam lorazepam zolpidem montelukast cetirizine loratadine fluoxetine paroxetine doxycycline
amoxicillin azithromycin ciprofloxacin metronidazole nitrofurantoin fluconazole valacyclovir isotretinoin
spironolactone liraglutide semaglutide warfarin clopidogrel furosemide losartan pantoprazole""".split()

# (train templates, held-out test templates) per intent. {a}/{b} = drug names.
TEMPLATES = {
    "dosage": ([
        "What is the usual dose of {a}?", "How much {a} should an adult take?", "how many mg of {a} per day",
        "What's the maximum daily dose for {a}?", "How often can I take {a}?", "Recommended dosage of {a} for adults?",
        "Can you tell me the starting dose of {a}", "Is there a max dose for {a}?", "{a} dosage instructions",
        "How should {a} be taken, with food or without?", "What strength does {a} usually come in?",
        "dose of {a} for elderly patients?",
    ], [
        "How many tablets of {a} can I have in a day?", "what amount of {a} is safe to take daily",
        "Tell me the dosing schedule for {a}.", "{a} - how much and how often?",
    ]),
    "side_effects": ([
        "What are the side effects of {a}?", "Does {a} cause weight gain?", "common adverse effects of {a}",
        "Can {a} make you dizzy?", "Is nausea a side effect of {a}?", "What are the serious side effects of {a}?",
        "{a} side effects list", "Does {a} cause insomnia?", "Any risks of taking {a} long term?",
        "Why do I feel tired on {a}?", "Can {a} cause hair loss?", "What reactions should I watch for with {a}?",
    ], [
        "is it normal to get headaches from {a}", "What bad effects can {a} have on the body?",
        "Could {a} be giving me stomach problems?", "adverse reactions reported for {a}?",
    ]),
    "interactions": ([
        "Can I take {a} with {b}?", "Is it safe to combine {a} and {b}?", "Does {a} interact with {b}?",
        "{a} and {b} interaction", "Any problems mixing {a} with {b}?", "Can {a} be taken together with {b}?",
        "Will {b} reduce the effect of {a}?", "drug interactions between {a} and {b}",
        "Should I avoid {b} while on {a}?", "Is {a} ok alongside {b}?", "What happens if I take {a} and {b} together?",
        "Is there a dangerous interaction between {a} and {b}?",
    ], [
        "My doctor gave me {a}, I already take {b}. Is that fine?", "{a} plus {b} - safe or not?",
        "Do {a} and {b} clash with each other?", "any contraindication for {a} with {b}",
    ]),
    "reviews": ([
        "What do patients say about {a}?", "How do people rate {a}?", "Reviews of {a}", "Is {a} worth it according to users?",
        "What are people's experiences with {a}?", "Do patients like {a}?", "user ratings for {a}",
        "How satisfied are patients with {a}?", "What's the average rating of {a}?", "patient feedback on {a}",
        "Has {a} worked well for most people?", "real user opinions about {a}",
    ], [
        "What has everyone's experience been on {a}?", "Would people recommend {a}?",
        "how happy are users taking {a}", "Is {a} popular with patients?",
    ]),
    "general": ([
        "What is {a} used for?", "What does {a} treat?", "Tell me about {a}", "What kind of drug is {a}?",
        "Why is {a} prescribed?", "What conditions is {a} approved for?", "Explain what {a} does",
        "Is {a} an antibiotic?", "What is the purpose of {a}?", "{a} indications", "How does {a} work?",
        "Who should take {a}?",
    ], [
        "What is {a} meant to help with?", "Give me an overview of {a}.", "{a} - what is it for?",
        "In what cases do doctors prescribe {a}?",
    ]),
}
PREFIXES = ["", "", "", "hey, ", "quick question: ", "Hi! ", "doctor here asked me - "]
SYSTEM = ("Classify the medicine question. Reply only with JSON: "
          '{"intent": one of ["dosage","side_effects","interactions","reviews","general"], '
          '"drugs": [lowercase drug names mentioned]}')


def make(n, drugs, templates_idx):
    rows = []
    for _ in range(n):
        intent = random.choice(INTENTS)
        tpl = random.choice(TEMPLATES[intent][templates_idx])
        a, b = random.sample(drugs, 2)
        names = [a, b] if "{b}" in tpl else [a]
        q = random.choice(PREFIXES) + tpl.format(a=a, b=b)
        q = q.lower() if random.random() < 0.2 else q
        label = json.dumps({"intent": intent, "drugs": names})
        rows.append({
            "question": q, "intent": intent, "drugs": names,
            # prompt/completion format -> TRL trains on the completion (JSON) only
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
            "completion": [{"role": "assistant", "content": label}],
        })
    return rows


if __name__ == "__main__":
    drugs = DRUGS[:]
    random.shuffle(drugs)
    test_drugs, train_drugs = drugs[:12], drugs[12:]
    train, test = make(3000, train_drugs, 0), make(400, test_drugs, 1)

    # self-check: no drug leakage between splits, labels are valid
    assert not {d for r in test for d in r["drugs"]} & {d for r in train for d in r["drugs"]}
    assert all(r["intent"] in INTENTS for r in train + test)

    out = Path("data"); out.mkdir(exist_ok=True)
    for name, rows in [("train", train), ("test", test)]:
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"train={len(train)} test={len(test)} | held-out test drugs: {sorted(test_drugs)}")
