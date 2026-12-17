"""Prompt conditions for grading ground-floor facades with a VLM.

Conditions
----------
- ``norubric``  (Condition 1): zero-shot, no grade definitions.
- ``rubric``    (Condition 2): zero-shot *with definitions* (Gehl's A-E scale
  is spelled out in the prompt). This is NOT few-shot: no example images.
- ``fewshot``   (Condition 3, optional): rubric + example images with their
  grades (true few-shot). Built in ``gehl.vlm`` because it needs images.

Every condition asks for the same JSON schema so the outputs are comparable.
"""

JSON_SCHEMA = """Respond with ONLY one JSON object, no other text, using exactly these keys:
{
  "facade_visible": true or false,   // is a building ground floor (street-level facade) visible clearly enough to grade?
  "grade": "A" | "B" | "C" | "D" | "E" | null,   // null only if facade_visible is false
  "transparency": "low" | "medium" | "high" | null,  // share of glass, windows, doors and openings on the ground floor
  "blank_wall": true or false,       // does blank / closed wall dominate the ground floor?
  "reason": "one short sentence"
}"""

NORUBRIC = f"""You are looking at a street-level photo.
Rate how active the ground-floor facades of the buildings along this street are,
on a scale from A (most active) to E (least active).
If no building ground floor is visible clearly enough to judge (e.g. highway, open land,
buildings hidden behind trees, fences or far set back), set facade_visible to false.

{JSON_SCHEMA}"""

# Grade definitions follow the facade evaluation scale in Gehl, Kaefer & Reigstad (2006),
# "Close encounters with buildings", Urban Design International 11:29-47, Fig. 17
# (checked against the paper's text; note C is 6-8 doors per 100 m there).
# Door counts are per 100 m of street; a single photo cannot measure 100 m,
# so they are given only as a feel for each grade, not as something to count.
RUBRIC_TEXT = """Jan Gehl's five grades for ground-floor facades (A = most active, E = least active):
A: Small units, many doors (15-20 per 100 m). Large variation in function. No blind and few
   passive units. Lots of character in facade relief. Good details and materials.
B: Relatively small units (10-14 doors per 100 m). Some variation in function. Few blind or
   passive units. Facade relief. Many details.
C: Mix of large and small units (6-8 doors per 100 m). Modest variation in function. Some blind
   and passive units. Modest facade relief. Few details.
D: Large units, almost no variation in function (2-5 doors per 100 m). Many blind or
   uninteresting units. No facade relief. Few or no details.
E: Large units, few or no doors (0-2 doors per 100 m). No visible variation in function. Blind or
   passive units. Uniform facades with no relief. Nothing to look at."""

RUBRIC = f"""You are an urban designer assessing a street-level photo.
Grade the ground-floor facades along this street using the scale below.
Judge from what is visible: size of units, number of doors and entrances, windows and
transparency, variety of uses, blank walls, and facade detail. Do not try to count doors
over 100 m; the numbers only describe what each grade typically looks like.

{RUBRIC_TEXT}

If no building ground floor is visible clearly enough to judge (e.g. highway, open land,
buildings hidden behind trees, fences or far set back), set facade_visible to false.

{JSON_SCHEMA}"""

FEWSHOT_INTRO = f"""You are an urban designer assessing street-level photos.
{RUBRIC_TEXT}

Here are example photos with their grades."""

FEWSHOT_QUERY = f"""Now grade this new photo the same way.
If no building ground floor is visible clearly enough to judge, set facade_visible to false.

{JSON_SCHEMA}"""

CONDITIONS = {"norubric": NORUBRIC, "rubric": RUBRIC}
