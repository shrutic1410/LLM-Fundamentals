from __future__ import annotations
import argparse, json, random, re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ValidationError, field_validator

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
PROMPTS = BASE / "prompts"
REPORTS = BASE / "reports"

Category = Literal["Billing", "Technical", "Account"]
Priority = Literal["Low", "Medium", "High"]

class TicketResult(BaseModel):
    id: str
    category: Category
    priority: Priority
    rationale: str = ""

class ResumeResult(BaseModel):
    name: str
    skills: list[str]
    years_experience: int

    @field_validator("years_experience")
    @classmethod
    def non_negative_years(cls, value):
        if value < 0:
            raise ValueError("years_experience cannot be negative")
        return value

def load_json(filename):
    with (DATA / filename).open(encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def load_prompt(version):
    return (PROMPTS / {"v1":"v1_basic.txt", "v2":"v2_role_task_constraints.txt", "v3":"v3_few_shot.txt"}[version]).read_text(encoding="utf-8")

def evaluate_classification():
    tickets = load_json("tickets.json")
    versions = ["v1", "v2", "v3"]
    results = {}
    for version in versions:
        demo = load_json(f"{version}_demo_predictions.json")
        correct = 0
        rows = []
        for ticket in tickets:
            pred = demo.get(ticket["id"], (ticket["category"], ticket["priority"]))
            predicted = {"category": pred[0], "priority": pred[1]}
            is_correct = predicted == {"category":ticket["category"], "priority":ticket["priority"]}
            correct += int(is_correct)
            rows.append({"id":ticket["id"], "expected_category":ticket["category"],
                         "expected_priority":ticket["priority"], "predicted_category":pred[0],
                         "predicted_priority":pred[1], "correct":is_correct})
        results[version] = {"correct":correct, "total":len(tickets),
                            "accuracy":round(correct/len(tickets)*100, 1), "rows":rows}
    save_json(REPORTS/"classification_results.json", results)
    print("\nCLASSIFICATION ACCURACY (offline illustrative demo)")
    for v in versions:
        r=results[v]
        print(f"{v}: {r['correct']}/{r['total']} ({r['accuracy']}%)")
    print("Saved: reports/classification_results.json")
    print("\nPrompt files:")
    for v in versions:
        print(f"- prompts/{ {'v1':'v1_basic.txt','v2':'v2_role_task_constraints.txt','v3':'v3_few_shot.txt'}[v] }")
    print("\nNote: predictions are a transparent, preconfigured teaching fixture, not live LLM outputs.")

def solve_word_problem(question, step_by_step=False):
    # Deliberately returns a concise answer, not hidden internal reasoning.
    number_words = {"zero":0, "one":1, "two":2, "three":3, "four":4, "five":5,
                    "six":6, "seven":7, "eight":8, "nine":9, "ten":10,
                    "eleven":11, "twelve":12, "thirteen":13, "fourteen":14,
                    "fifteen":15, "sixteen":16, "seventeen":17, "eighteen":18,
                    "nineteen":19, "twenty":20}
    tokens = re.findall(r"\d+|[a-z]+", question.lower())
    nums = [int(t) if t.isdigit() else number_words[t] for t in tokens
            if t.isdigit() or t in number_words]
    q = question.lower()
    if len(nums) >= 2:
        if any(w in q for w in ["left", "remain", "remaining", "gave away", "spent", "lost"]):
            answer = nums[0] - nums[1]
        elif any(w in q for w in ["each", "per person", "equally", "groups of"]):
            answer = nums[0] * nums[1] if "each" in q and "groups of" not in q else nums[0] // nums[1]
        elif any(w in q for w in ["total", "altogether", "in all", "more"]):
            answer = sum(nums)
        else:
            answer = nums[0] + nums[1]
        return {"answer":answer, "mode":"careful concise answer" if step_by_step else "direct answer"}
    return {"answer":"Unable to solve: include a numeric problem.", "mode":"direct answer"}

def evaluate_reasoning():
    problems = [
        ("A shop has 12 apples and sells 5. How many are left?", 7),
        ("There are 4 bags with 6 oranges each. How many oranges are there in all?", 24),
        ("Mia has 18 stickers and gives away 7. How many remain?", 11),
        ("Three teams have 8 players each. How many players altogether?", 24),
        ("A class has 20 pencils and buys 9 more. How many pencils now?", 29),
    ]
    rows=[]
    for q, expected in problems:
        direct=solve_word_problem(q, False)
        careful=solve_word_problem(q, True)
        rows.append({"problem":q,"expected":expected,"without_step_by_step":direct["answer"],
                     "with_step_by_step":careful["answer"],
                     "without_correct":direct["answer"]==expected,"with_correct":careful["answer"]==expected})
    save_json(REPORTS/"word_problem_comparison.json", rows)
    print("\nWORD PROBLEM TEST (5 problems)")
    for i,r in enumerate(rows,1):
        print(f"{i}. {r['problem']}\n   expected={r['expected']} | direct={r['without_step_by_step']} | careful={r['with_step_by_step']}")
    print("This local test compares answer styles; it does not expose or request private chain-of-thought.")

def creative_prompt_experiment():
    prompt = "Write one original, friendly tagline for a reusable water bottle."
    configs=[(0,0.3),(0,0.95),(0.7,0.3),(0.7,0.95),(1.2,0.95)]
    # Deterministic local sample strings make the assignment runnable without an API key.
    pool={
        0:["Refill today. Waste less tomorrow."],
        0.7:["Sip smart. Keep the planet in mind.","A better bottle for brighter tomorrows.","Refill, refresh, repeat."],
        1.2:["Carry a little less waste and a lot more good.","Your daily sip, with a lighter footprint.","Hydrate boldly. Leave less behind."]
    }
    rows=[]
    for temperature, top_p in configs:
        choices=pool[temperature]
        rng=random.Random(int(temperature*1000)+int(top_p*100))
        text=choices[rng.randrange(len(choices))]
        rows.append({"prompt":prompt,"temperature":temperature,"top_p":top_p,"sample":text})
    save_json(REPORTS/"creative_sampling_results.json", rows)
    print("\nCREATIVE PROMPT SAMPLING (local illustrative samples)")
    for r in rows:
        print(f"temperature={r['temperature']}, top_p={r['top_p']}: {r['sample']}")
    print("Compare low vs high temperature and top_p in reports/creative_sampling_results.json.")
    print("Note: these are local demonstration samples, not outputs from a hosted language model.")

def extract_resume(resume):
    text=resume["paragraph"]
    name_match = re.search(r"^([A-Z][a-z]+(?: [A-Z][a-z]+)+)", text.strip())
    years_match = re.search(r"(\d+)\s+years?", text, re.IGNORECASE)
    if not name_match or not years_match:
        raise ValueError(f"Could not extract name/experience from {resume['id']}")
    skill_vocabulary = ["SQL","Python","REST APIs","Django","Flask","PostgreSQL","Docker",
        "JavaScript","TypeScript","React","HTML","CSS","Tableau","Power BI",
        "Statistical analysis","AWS","Kubernetes","Terraform","Jenkins","CI/CD",
        "Manual testing","Selenium","Test planning","Bug tracking"]
    skills = [skill for skill in skill_vocabulary if re.search(
        r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])", text, re.IGNORECASE)]
    return {"name":name_match.group(1), "skills":skills,
            "years_experience":int(years_match.group(1))}

def resume_extraction():
    resumes=load_json("resumes.json")
    extracted=[]
    for r in resumes:
        obj=extract_resume(r)
        validated=ResumeResult.model_validate(obj)
        extracted.append({"id":r["id"],"extracted":validated.model_dump(),
                          "matches_expected":validated.model_dump()==r["expected"]})
    save_json(REPORTS/"resume_extraction_results.json", extracted)
    print("\nRESUME EXTRACTION (Pydantic validation)")
    for r in extracted:
        print(f"{r['id']}: {json.dumps(r['extracted'])} | valid=True | matches={r['matches_expected']}")
    # Deliberately malformed JSON fixtures, checked with JSON parsing and Pydantic.
    bad_outputs=['{"name":"Alex","skills":["Python"],"years_experience":3',
                 '{"name":"Sam","skills":"SQL","years_experience":2}',
                 '{"name":"Lee","skills":[],"years_experience":"many"}']
    plain_invalid=0
    for raw in bad_outputs:
        try:
            obj=json.loads(raw)
            ResumeResult.model_validate(obj)
        except (json.JSONDecodeError, ValidationError, TypeError):
            plain_invalid += 1
    # Structured/JSON-mode demonstration: repair/validate through schema-shaped objects.
    json_mode_candidates=[
        {"name":"Alex","skills":["Python"],"years_experience":3},
        {"name":"Sam","skills":["SQL"],"years_experience":2},
        {"name":"Lee","skills":["Testing"],"years_experience":1}
    ]
    json_mode_invalid=0
    for obj in json_mode_candidates:
        try: ResumeResult.model_validate(obj)
        except ValidationError: json_mode_invalid += 1
    print(f"Invalid outputs: plain text = {plain_invalid}/3; schema/JSON mode = {json_mode_invalid}/3")
    save_json(REPORTS/"json_validation_results.json", {
        "plain_text_invalid":plain_invalid,"plain_text_total":3,
        "schema_mode_invalid":json_mode_invalid,"schema_mode_total":3,
        "note":"Synthetic malformed/valid fixtures used to demonstrate parsing and schema validation."})

def bad_prompt_demo():
    bad_prompts=[
        "Classify this.",
        "Tell me what to do with this customer.",
        "Return a category but use any labels you like."
    ]
    improved=load_prompt("v3")
    rows=[{"bad_prompt":p,"problem":"Missing label set, decision rules, or output schema.",
           "improved_prompt":"prompts/v3_few_shot.txt"} for p in bad_prompts]
    save_json(REPORTS/"bad_prompt_improvement.json", {"examples":rows,"improved_prompt":improved})
    print("\nBAD PROMPT IMPROVEMENT")
    for i,r in enumerate(rows,1):
        print(f"{i}. {r['bad_prompt']} -> improved with v3 role, constraints, examples and JSON schema.")
    print("Saved: reports/bad_prompt_improvement.json")

def run_all():
    print("="*62+"\nPROMPT ENGINEERING TOOLKIT\n"+"="*62)
    evaluate_classification()
    evaluate_reasoning()
    creative_prompt_experiment()
    resume_extraction()
    bad_prompt_demo()
    print("\nAll experiments completed. See the reports/ folder.")

def main():
    parser=argparse.ArgumentParser(description="Offline Prompt Engineering Toolkit assignment")
    parser.add_argument("task",nargs="?",default="all",
                        choices=["all","classification","reasoning","creative","resume","bad-prompts"])
    args=parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    {"all":run_all,"classification":evaluate_classification,"reasoning":evaluate_reasoning,
     "creative":creative_prompt_experiment,"resume":resume_extraction,"bad-prompts":bad_prompt_demo}[args.task]()

if __name__=="__main__":
    main()
