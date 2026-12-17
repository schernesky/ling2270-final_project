"""
LING 2270 Final Project - Data processing

1. Axis notation
    dn   dual, nondual                               (whole sentence)
    sv   exist, percept, obs                         (subject and verb)
    oam  objective, apparent, manifest               (theme)
    onp  symbolic, meta, qualified, qualified_meta   (deep object NP)

2. Input files
    onp.csv  one row per object: Name, Qualities, Perceive, Type
             (Qualities, Perceive, Type are JSON lists of options)
    sv.csv   one row per sv level: Subject, Verb, Observed, Agent

3. Output
    pairs.csv  pair_id, object_id, object, perceive, axis, op, op_id,
               pass1, pass2  

Prereqs: none             

Run: python3 data.py (onp.csv and sv.csv in the working directory)

"""

import csv
import json
import random
import itertools

# -------------- Global variables -------------- #
# Global filenames
ONP_CSV = "onp.csv"
SV_CSV = "sv.csv"
OUT_PAIRS = "pairs.csv"
OUT_SENTENCES = "sentences.csv"

# Global config
SEED = 0
SHARED_NOISE = True  # one microvariation draw per pair, used by both sentences

# Linguistic assumptions
## "a" vs. "an" vs. "" determination
MASS_TYPES = [["emotion", "feeling"], ["sensation"], ["taste"]] # uncountable nouns
REALITY = {"reality": True, "brahman": False, "truth": False}  # whether it takes an article
YU_WORDS = {"utensil", "unique", "uniform", "useful", "usual", "unit", "one"}

## Axes
AXES = {
    "dn": ["dual", "nondual"],
    "sv": ["exist", "percept", "obs"],
    "oam": ["objective", "apparent", "manifest"],
    "onp": ["symbolic", "meta", "qualified", "qualified_meta"],
}
# valid movements along an axis
EDGES = {  
    "dn": [("dual", "nondual")],
    "sv": [("exist", "percept"), ("percept", "obs")],
    "oam": [("objective", "apparent"), ("apparent", "manifest")],
    "onp": [("symbolic", "meta"), ("symbolic", "qualified"),
            ("meta", "qualified_meta"), ("qualified", "qualified_meta")],
}
AXIS_ORDER = list(AXES)

# -------------- Helper functions -------------- #
def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

# retrieve "a" , "an" , or ""
def avan(post, mass=False):
    # directly followed by ["emotion", "feeling"], ["sensation"], or ["taste"] ONP
    if mass:
        return ""
    
    first = post.split()[0].lower().strip(",") # get first letter of post
    if first in YU_WORDS:
        return "a" # "yu" words preceded by "a"
    return "an" if first[0] in "aeiou" else "a" # check for vowel

# add a determiner (this, a, an, NA) to post and return
def det(post, mode, mass=False):
    if mode == "this":
        return f"this {post}"
    a = avan(post, mass)
    return f"{a} {post}" if a else post

# -------------- Rendering -------------- #
# Pull all of the contexts words
def pull_words(obj, sv, rng):
    return {
        "verb" : {
                "exist": rng.choice(sv["exist"]["verbs"]),
                "percept": rng.choice(sv["percept"]["verbs"] + obj["perceive"]),
                "obs": rng.choice(sv["obs"]["verbs"]),
            },
        "agent" : {
            "exist": rng.choice(sv["exist"]["agents"]),
            "percept": rng.choice(sv["percept"]["agents"]),
            "obs": rng.choice(sv["obs"]["agents"]),
        },
        "quality" : rng.choice(obj["qualities"]),
        "type" : rng.choice(obj["type"] + ["object"]),
        "reality" : rng.choice(list(REALITY)),
    }


# ONPs go first, specified by the object; ONP feature; context qualities and type
def render_onp(onp, obj, context):
    # returns phrase and mass bool
    name = obj["name"]
    named = det(name, "a", obj["mass"]) # add det to name

    if onp == "symbolic":
        return name, obj["mass"] # water bottle
    if onp == "meta":
        return f"object called {named}", False # object called a water bottle
    if onp == "qualified":
        return f"{context['quality']} {context['type']}", False # thin cylindrical container
    return f"{context['quality']} {context['type']} called {named}", False # qualified_meta, 
        # thin cylindrical container called a water bottle

# Theme second, specified by OAM axis feature, ONP axis feature, object, context
def render_theme(oam, onp, obj, context, mode, observed_prefix):
    # note. mode is for this vs a/an and is used for DN
    
    deepnp, mass = render_onp(onp, obj, context)

    pre = observed_prefix + " " if observed_prefix else ""
        # specifically for the observer case, where "observed" is added at the beginning of the theme
    
    if oam == "objective":
        return det(pre + deepnp, mode, mass and not pre) # mass would become countable with observed pre
        # return the deep NP
    
    appearance = f"{pre}appearance of {det(deepnp, 'a', mass)}"
    if oam == "apparent":
        return det(appearance, mode)
        # 
    
    word = context["reality"]
    if mode == "this":
        head = f"this {word}"
        # "this" overrides
    else:
        head = det(word, "a") if REALITY[word] else word
    return f"{head} manifest as {det(appearance, 'a')}"

def main():
    rng = random.Random(SEED)
    
    # --- Load objects --- #
    # get a list of dictionaries for each object
    objects = []
    for i, row in enumerate(read_csv(ONP_CSV)): # each row is an object, n=80
        obj = {"id": i, "name": row["Name"].strip()}
        for col in ("Qualities", "Perceive", "Type"):
            obj[col.lower()] = json.loads(row[col])
        obj["mass"] = obj["type"] in MASS_TYPES
        objects.append(obj)
   

    # --- Load SV config --- #
    # get a list of dictionaries for each SV feature
    sv = {}
    for row in read_csv(SV_CSV):
        observed = row["Observed"].split()
        sv[row["SV"]] = {
            "subject": row["Subject"],
            "verbs": [v.strip() for v in row["Verb"].split(",")],
            "observed": row["Observed"],
            "observed_prefix": " ".join(observed[:-1]),  # "observed object" -> "observed"
            "agents": [a.strip() for a in row["Agent"].split(",")],
        }

    # --- Get operations --- #
    # every one-axis adjacent move, in tuple form (axis of move, start, end)
    ops = []
    for axis in AXIS_ORDER:
        for a, b in EDGES[axis]:
            ops.append((axis, a, b))
            ops.append((axis, b, a))

    # get indexes for each operation
    op_ids = {op: i for i, op in enumerate(ops)}

    # all possible feature configurations
    states = list(itertools.product(*AXES.values()))

    sentences = {}
    pairs = []

    # --- Produce outputs for each object-state-operation
    for obj in objects:
        for state in states:

            # get current feature for each axis
            dn, svl, oam, onp = state
            svrow = sv[svl]


            # go through all operations
            for axis, a, b in ops:
                
                k = AXIS_ORDER.index(axis)
                if state[k] != a: # if we are not on the active axis
                    continue

                # get target features
                target = state[:k] + (b,) + state[k + 1:]
                    # keep everything before k, b at k (new feature), copy everything after
                dnT, svlT, oamT, onpT = target # pass2 feature specs
                svTrow = sv[svlT]
                
                # --- pass 1 ---
                # pull new words
                ctx1 = pull_words(obj, sv, rng)

                if dn == "dual":
                    theme = render_theme(oam, onp, obj, ctx1, "a", svrow["observed_prefix"])
                    verb = ctx1["verb"][svl]
                    s = f"{svrow['subject']} {verb} {theme}"
                else:
                    theme = render_theme(oam, onp, obj, ctx1, "this", "")
                    result = f"{svrow['observed']}-{ctx1['agent'][svl]}"
                    s = f"me and {theme} produce {det(result, 'a')}"

                pass1 = s[0].upper() + s[1:]

                # --- pass 2 ---
                ctx2 = ctx1 if SHARED_NOISE else pull_words(obj, sv, rng)

                if dnT == "dual":
                    theme = render_theme(oamT, onpT, obj, ctx2, "a", svTrow["observed_prefix"])
                    verb = ctx2["verb"][svlT]
                    sT = f"{svTrow['subject']} {verb} {theme}"
                else:
                    theme = render_theme(oamT, onpT, obj, ctx2, "this", "")
                    result = f"{svTrow['observed']}-{ctx2['agent'][svlT]}"
                    sT = f"me and {theme} produce {det(result, 'a')}"

                pass2 = sT[0].upper() + sT[1:]

                pairs.append({
                    "pair_id": len(pairs),
                    "object_id": obj["id"],
                    "object": obj["name"],
                    "perceive": obj["perceive"][0], # type of object (seen object, sensation, etc.)
                    "axis": axis, # "category" of operation
                    "op": f"{axis}:{a}->{b}", # name operation a -> b
                    "op_id": op_ids[(axis, a, b)],
                    "pass1": pass1,
                    "pass2": pass2,
                })

    # write out
    with open(OUT_PAIRS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)



if __name__ == "__main__":
    main()