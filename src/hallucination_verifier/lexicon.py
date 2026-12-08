"""Small hand-curated lexical resources used by the offline verifier."""

from __future__ import annotations

STOPWORDS = frozenset(
    """a an the and or but if then than that this these those there here of in on at to for from by
    with without within into onto upon about above below over under between among through during
    before after since until while as is are was were be been being am do does did doing done have
    has had having will would shall should can could may might must it its it's itself he him his
    himself she her hers herself they them their theirs themselves we us our ours you your yours
    i me my mine who whom whose which what when where why how all any both each few more most other
    some such only own same so too very just also not no nor never s t don't also well even still
    yet however although though because whether either neither one ones up down out off again
    further once per via like many much several often usually generally typically widely known
    called named including include includes considered regarded commonly first-ever etc""".split()
)

NEGATION_CUES = frozenset(
    """not no never none nobody nothing neither nor cannot cant without lacks lack lacked
    false untrue incorrect myth denied deny denies refuted""".split()
)

# Irregular verb forms mapped to their lemma so that the stemmer can align
# "began" with "begin", "won" with "win" and so on.
IRREGULAR = {
    "was": "be", "were": "be", "is": "be", "are": "be", "been": "be", "am": "be",
    "has": "have", "had": "have", "did": "do", "does": "do", "done": "do",
    "began": "begin", "begun": "begin", "wrote": "write", "written": "write",
    "built": "build", "made": "make", "gave": "give", "given": "give", "took": "take",
    "taken": "take", "led": "lead", "became": "become", "went": "go", "gone": "go",
    "ran": "run", "sold": "sell", "bought": "buy", "held": "hold", "knew": "know",
    "known": "know", "grew": "grow", "grown": "grow", "flew": "fly", "flown": "fly",
    "fell": "fall", "fallen": "fall", "rose": "rise", "risen": "rise", "said": "say",
    "told": "tell", "thought": "think", "brought": "bring", "taught": "teach",
    "caught": "catch", "fought": "fight", "sent": "send", "spent": "spend",
    "meant": "mean", "kept": "keep", "met": "meet", "paid": "pay", "stood": "stand",
    "drove": "drive", "driven": "drive", "chose": "choose", "chosen": "choose",
    "spoke": "speak", "spoken": "speak", "broke": "break", "broken": "break",
    "drew": "draw", "drawn": "draw", "threw": "throw", "thrown": "throw", "shown": "show",
    "saw": "see", "seen": "see", "ate": "eat", "eaten": "eat", "won": "win", "lost": "lose",
    "struck": "strike", "sank": "sink", "sunk": "sink", "froze": "freeze", "frozen": "freeze",
    "hid": "hide", "hidden": "hide", "rode": "ride", "lay": "lie", "laid": "lay",
    "got": "get", "gotten": "get", "felt": "feel", "left": "leave", "lit": "light",
    "dug": "dig", "fed": "feed", "bore": "bear", "swam": "swim", "sang": "sing",
    "sung": "sing", "rang": "ring", "shook": "shake", "woke": "wake", "wore": "wear",
    "worn": "wear", "children": "child", "people": "person", "men": "man", "women": "woman",
    "mice": "mouse", "teeth": "tooth", "feet": "foot", "geese": "goose", "larger": "large",
    "largest": "large", "better": "good", "best": "good", "worse": "bad", "worst": "bad",
}  # fmt: skip

# Pairs of words whose presence on opposite sides signals a contradiction.
ANTONYM_PAIRS = [
    ("largest", "smallest"), ("biggest", "smallest"), ("highest", "lowest"), ("longest", "shortest"),
    ("tallest", "shortest"), ("oldest", "youngest"), ("oldest", "newest"), ("first", "last"),
    ("before", "after"), ("increase", "decrease"), ("increased", "decreased"), ("rise", "fall"),
    ("rose", "fell"), ("more", "less"), ("more", "fewer"), ("above", "below"), ("north", "south"),
    ("east", "west"), ("northern", "southern"), ("eastern", "western"), ("true", "false"),
    ("win", "lose"), ("won", "lost"), ("victory", "defeat"), ("open", "closed"), ("alive", "dead"),
    ("hot", "cold"), ("older", "younger"), ("earliest", "latest"), ("maximum", "minimum"),
    ("majority", "minority"), ("inside", "outside"), ("success", "failure"), ("succeeded", "failed"),
    ("accept", "reject"), ("accepted", "rejected"), ("legal", "illegal"), ("possible", "impossible"),
    ("visible", "invisible"), ("positive", "negative"), ("male", "female"), ("start", "end"),
    ("import", "export"), ("buy", "sell"), ("bought", "sold"), ("gain", "loss"), ("gained", "lost"),
    ("expand", "shrink"), ("warm", "cool"), ("wet", "dry"), ("heavy", "light"), ("fast", "slow"),
    ("faster", "slower"), ("early", "late"), ("earlier", "later"), ("ancient", "modern"),
    ("rich", "poor"), ("strong", "weak"), ("safe", "dangerous"), ("cheap", "expensive"),
    ("cheaper", "expensive"), ("deep", "shallow"), ("wide", "narrow"), ("include", "exclude"),
    ("allowed", "banned"), ("permitted", "prohibited"), ("allowed", "prohibited"),
    ("approved", "rejected"), ("support", "oppose"), ("supported", "opposed"), ("agree", "disagree"),
    ("same", "different"), ("always", "never"), ("all", "none"), ("everyone", "nobody"),
    ("finite", "infinite"), ("natural", "artificial"), ("natural", "synthetic"),
    ("herbivore", "carnivore"), ("herbivorous", "carnivorous"), ("solid", "liquid"), ("solid", "gas"),
    ("liquid", "gas"), ("acidic", "alkaline"), ("upper", "lower"), ("higher", "lower"),
    ("larger", "smaller"), ("bigger", "smaller"), ("longer", "shorter"), ("heavier", "lighter"),
    ("hotter", "colder"), ("warmer", "colder"), ("benign", "malignant"), ("public", "private"),
    ("domestic", "foreign"), ("internal", "external"), ("minor", "major"), ("rural", "urban"),
    ("west", "east"), ("summer", "winter"), ("day", "night"), ("land", "sea"),
    ("arrive", "depart"), ("entered", "exited"), ("born", "died"), ("birth", "death"),
    ("odd", "even"), ("prime", "composite"), ("conductor", "insulator"), ("vertebrate", "invertebrate"),
    ("mammal", "reptile"), ("mammal", "fish"), ("mammal", "bird"), ("planet", "star"),
    ("democracy", "monarchy"), ("republic", "monarchy"), ("freshwater", "saltwater"),
    ("decreases", "increases"), ("lowers", "raises"), ("reduce", "increase"), ("reduces", "increases"),
    ("slowed", "accelerated"), ("absorb", "reflect"), ("absorbs", "reflects"), ("attract", "repel"),
    ("oxygen", "carbon dioxide"), ("clockwise", "counterclockwise"), ("lowest", "highest"),
]  # fmt: skip

SYNONYM_GROUPS = [
    {"big", "large", "huge", "enormous", "vast", "massive"},
    {"small", "little", "tiny", "minor"},
    {"begin", "start", "commence", "launch", "initiate"},
    {"end", "finish", "conclude", "terminate"},
    {"locate", "situate", "lie", "sit", "base"},
    {"buy", "purchase", "acquire"},
    {"show", "demonstrate", "reveal", "indicate"},
    {"help", "assist", "aid"},
    {"author", "writer", "novelist"},
    {"write", "author", "pen", "compose"},
    {"car", "automobile", "vehicle"},
    {"kill", "murder", "slay", "assassinate"},
    {"famous", "renowned", "celebrated", "notable", "prominent"},
    {"approximately", "about", "around", "roughly", "nearly", "circa"},
    {"use", "utilize", "employ"},
    {"found", "establish", "create", "form"},
    {"country", "nation", "state"},
    {"rapid", "fast", "quick", "swift"},
    {"award", "prize", "honor", "honour"},
    {"main", "primary", "principal", "chief", "major", "leading"},
    {"speed", "velocity"},
    {"pupil", "student"},
    {"doctor", "physician"},
    {"illness", "disease", "sickness", "condition"},
    {"child", "kid"},
    {"tall", "high"},
    {"height", "altitude", "elevation"},
    {"die", "perish"},
    {"invent", "devise", "create", "develop", "design"},
    {"discover", "find", "identify"},
    {"receive", "win", "earn", "get", "obtain"},
    {"city", "metropolis"},
    {"ocean", "sea"},
    {"capital", "seat"},
    {"move", "relocate", "migrate"},
    {"marry", "wed"},
    {"company", "firm", "business", "corporation", "enterprise"},
    {"president", "head", "leader"},
    {"chemist", "scientist"},
    {"physicist", "scientist"},
    {"compound", "substance", "chemical"},
    {"build", "construct", "erect"},
    {"complete", "finish"},
    {"publish", "release", "issue"},
    {"meter", "metre"},
    {"color", "colour"},
    {"center", "centre"},
    {"theater", "theatre"},
    {"gray", "grey"},
    {"produce", "generate", "make", "manufacture"},
    {"contain", "include", "comprise", "hold"},
    {"rule", "reign", "govern"},
    {"cause", "lead", "result"},
    {"near", "close"},
    {"people", "person", "population", "inhabitant", "resident"},
    {"grow", "rise", "increase", "climb", "surge"},
]

DEMONYMS = {
    "france": "french", "germany": "german", "italy": "italian", "spain": "spanish",
    "japan": "japanese", "china": "chinese", "america": "american", "britain": "british",
    "england": "english", "russia": "russian", "india": "indian", "egypt": "egyptian",
    "greece": "greek", "canada": "canadian", "mexico": "mexican", "australia": "australian",
    "brazil": "brazilian", "poland": "polish", "netherlands": "dutch", "holland": "dutch",
    "sweden": "swedish", "ireland": "irish", "scotland": "scottish", "portugal": "portuguese",
    "norway": "norwegian", "denmark": "danish", "turkey": "turkish", "korea": "korean",
    "austria": "austrian", "switzerland": "swiss", "belgium": "belgian", "argentina": "argentine",
    "persia": "persian", "rome": "roman", "israel": "israeli", "kenya": "kenyan",
    "nigeria": "nigerian", "vietnam": "vietnamese", "thailand": "thai", "finland": "finnish",
}  # fmt: skip

HEDGES = (
    "i think",
    "i believe",
    "i'm not sure",
    "i am not sure",
    "it seems",
    "it appears",
    "possibly",
    "perhaps",
    "maybe",
    "might be",
    "may be",
    "could be",
    "likely",
    "probably",
    "allegedly",
    "reportedly",
    "it is said",
    "some say",
    "as far as i know",
    "to my knowledge",
    "as of my knowledge cutoff",
    "as of my last update",
    "i cannot verify",
    "i can't verify",
    "unclear",
    "uncertain",
    "approximately",
    "roughly",
    "it is believed",
    "is thought to",
)

OVERCONFIDENCE = (
    "definitely",
    "certainly",
    "undoubtedly",
    "without a doubt",
    "absolutely",
    "guaranteed",
    "100%",
    "always",
    "never",
    "proven fact",
    "it is a fact",
    "undeniably",
    "unquestionably",
)
