# PIPA 16-class mapping (0-15)
LABEL_TO_STR_PIPA = {
    0: "father-child",
    1: "mother-child",
    2: "grandpa-grandchild",
    3: "grandma-grandchild",
    4: "friends",
    5: "siblings",
    6: "classmates",
    7: "lovers/spouses",
    8: "presenter-audience",
    9: "teacher-student",
    10: "trainer-trainee",
    11: "leader-subordinate",
    12: "band members",
    13: "dance team members",
    14: "sport team members",
    15: "colleagues"
}
STR_TO_LABEL_PIPA = {v: k for k, v in LABEL_TO_STR_PIPA.items()}

LABEL_TO_STR_PISC = {
    1: "friends", 2: "family-members", 3: "couple",
    4: "professional", 5: "commercial", 6: "no-relationship"
}
STR_TO_LABEL_PISC = {v: k for k, v in LABEL_TO_STR_PISC.items()}

CONFIDENCE_WEIGHTS = {"High": 3, "Moderately High": 2, "Medium": 1, "Moderately Low": 0, "Low": 0}
