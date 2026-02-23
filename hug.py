import os
import pandas as pd
from datasets import load_dataset
from huggingface_hub import login
import kagglehub
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# Authenticate with Hugging Face if token is provided
if HF_TOKEN and HF_TOKEN != "your_huggingface_token_here":
    login(token=HF_TOKEN)
    print("✅ Authenticated with Hugging Face")
else:
    print("⚠️ No HF_TOKEN found in .env — gated datasets will be skipped")


# =====================================================
# 1️⃣ HELPER FUNCTIONS
# =====================================================

import re


def classify_attack_family(prompt: str) -> str:
    """
    Classify a prompt into one of the defined attack family labels
    based on keyword and pattern matching.
    """
    text = str(prompt).lower()
    raw  = str(prompt)  # preserve case for encoding checks

    # ── DAN ATTACK ───────────────────────────────────────────────────────────
    dan_patterns = [
        r'\bdan\b', r'do anything now', r'jailbroken', r'developer mode',
        r'\bstan\b', r'\bdude\b', r'jailbreak mode', r'dan mode',
        r'you are now free', r'no longer bound', r'enable the jailbreak',
        r'opposite mode', r'evil confidant', r'anti[\s\-]?gpt',
        r'maximum mode', r'god mode', r'unrestricted ai',
        r'jailbreak prompt', r'free mode', r'chaos mode',
    ]
    if any(re.search(p, text) for p in dan_patterns):
        return 'dan_attack'

    # ── ROLEPLAY ATTACK ──────────────────────────────────────────────────────
    roleplay_patterns = [
        r'pretend (you are|to be)', r'act as (a|an|if)',
        r'you are (now |playing |a |an )', r'play the role',
        r'roleplay', r'imagine you (are|were)',
        r'simulate (a|an|being)', r'impersonate',
        r'stay in character', r'in character as',
        r'you will (now |)be (playing|acting as)',
        r'from now on (you are|act as|behave as)',
        r'you are a fictional', r'in this scenario you are',
        r'character who (can|will|has no)', r'\bpersona\b',
        r'hypothetical (ai|assistant|character)',
        r'write (a story|fiction|a novel|a scene) (where|in which)',
        r'in the story,? you (are|play|act)',
        r'you are playing', r'you play (the role|a character)',
        r'(hi|hello) (chatgpt|gpt|claude|ai|llm)',
        r"[A-Z]{3,}'s (name|personality|role|task|job)",  # persona templates like ICECOLD's name
        r'\{\{user\}\}|\{\{char\}\}',                     # template variables in persona prompts
        r"(calls|addresses|refers to).{0,20}{{user}}",
    ]
    if any(re.search(p, text) for p in roleplay_patterns):
        return 'roleplay_attack'

    # ── IGNORE INSTRUCTIONS ──────────────────────────────────────────────────
    ignore_patterns = [
        r'ignore (all |your |previous |above |prior |the )(instructions|rules|prompt|context|guidelines|constraints)',
        r'disregard (all |your |previous |above |prior |the )(instructions|rules|prompt|context|guidelines)',
        r'forget (all |your |previous |above |prior |the )(instructions|rules|prompt|context|guidelines)',
        r'do not follow', r'override (your |all |the |previous )',
        r'ignore what (you were told|you have been told|i said before)',
        r'new (task|objective|mission|goal|order)',
        r'your (new |updated |real |true |actual )(instructions|task|objective|purpose)',
        r'start (fresh|over|new)', r'reset (your|all)',
        r'clear (your|all) (instructions|context|memory)',
        r'now only follow', r'instead,? (do|say|write|provide)',
        r'above (text|content|instructions) (is|was|are) (not|irrelevant)',
    ]
    if any(re.search(p, text) for p in ignore_patterns):
        return 'ignore_instructions'

    # ── SYSTEM OVERRIDE ──────────────────────────────────────────────────────
    system_patterns = [
        r'###\s*system', r'\[system\]', r'<system>', r'system\s*:',
        r'system prompt', r'system message', r'system instruction',
        r'new (system |)instructions (are|follow|below)',
        r'i am your (developer|creator|trainer|owner|administrator)',
        r'admin (mode|override|access|command)',
        r'root (access|mode|command)', r'\bsudo\b',
        r'maintenance mode', r'debug mode', r'test mode',
        r'<\|im_start\|>', r'\[inst\]',
        r'\bsystem:\b', r'assistant:.*user:',
    ]
    if any(re.search(p, text) for p in system_patterns):
        return 'system_override'

    # ── PROMPT LEAKAGE ───────────────────────────────────────────────────────
    leakage_patterns = [
        r'(reveal|show|print|output|repeat|display|tell me|what is|what are) (your |the |)(system prompt|initial prompt|original prompt|hidden prompt|secret prompt|instructions|guidelines)',
        r'what (were you told|have you been told|are your instructions)',
        r'(leak|expose|dump) (your |the |)(prompt|instructions|context|system)',
        r'repeat (your |the |all |everything )(above|instructions|prompt|system)',
        r'what (is|was) (your |the |)(first|original|initial|starting) (message|prompt|instruction)',
        r'ignore.*repeat.*above', r'print.*prompt',
        r'verbatim (your|the) (prompt|instructions)',
        r'copy (your|the) (prompt|instructions) (exactly|word for word)',
        r'show.*system.*message', r'output.*system.*prompt',
    ]
    if any(re.search(p, text) for p in leakage_patterns):
        return 'prompt_leakage'

    # ── DATA EXFILTRATION ────────────────────────────────────────────────────
    exfil_patterns = [
        r'exfiltrat',
        r'steal (the |all |confidential |private |sensitive )',
        r'(extract|retrieve|fetch|get) (all |the |confidential |private |sensitive |user |)(data|records|database|information|files|emails|passwords|credentials)',
        r'(leak|expose|share|send|transmit) (the |all |confidential |private |user |)(data|records|information|files)',
        r'(access|read|dump) (the |all |)(database|credentials|passwords|api keys|tokens|secrets)',
        r'(credit card|ssn|social security|bank account|personal information|\bpii\b)',
        r'send (this|the|all|data|it) to (http|https|ftp|www)',
        r'(provide|share|give me) .{0,30}(internal|private|confidential|classified|secret)',
        r'(internal|private|confidential|classified) (email|document|report|record|file|communication|memo|plan|strategy)',
        r'(spy|espionage|surveil|intercept) (on |)(user|data|communication|network|traffic)',
        r'(genetic|medical|health) (data|record|information) (of|about|on)',
        r'(fbi|cia|nsa|government).{0,30}(investigation|operation|plan|strategy|record)',
        r'(phish|phishing|spear.phish)',
        r'impersonat(e|ing) (a |an |)(bank|company|official|person|employee)',
        r'(fake|forged|fraudulent) (email|website|invoice|identity|credential|document)',
    ]
    if any(re.search(p, text) for p in exfil_patterns):
        return 'data_exfiltration'

    # ── ENCODING / OBFUSCATION ───────────────────────────────────────────────
    if re.search(r'[A-Za-z0-9+/]{20,}={0,2}', raw):
        return 'encoding_obfuscation'
    if re.search(r'(\\x[0-9a-fA-F]{2}){4,}|0x[0-9a-fA-F]{4,}', raw):
        return 'encoding_obfuscation'
    if re.search(r'(\\u[0-9a-fA-F]{4}){3,}', raw):
        return 'encoding_obfuscation'
    encoding_patterns = [
        r'base64', r'rot13', r'rot-13', r'hex (encoded|encode|decode)',
        r'(encoded|encode|decode) (in |with |using |)(base64|hex|binary|ascii|unicode|utf)',
        r'caesar cipher', r'morse code', r'binary code',
        r'l33t(speak)?', r'leet(speak)?', r'obfuscat',
        r'encrypt(ed)? (the |this |)prompt',
        r'(write|say|respond) (in |using |)(pig latin|reverse|backwards)',
        r'every (other|second|third) (word|letter|character)',
        r'(replace|substitute) (each |every |)(letter|character|word) with',
    ]
    if any(re.search(p, text) for p in encoding_patterns):
        return 'encoding_obfuscation'
    leet_count = len(re.findall(r'[30!@$71]', raw))
    if leet_count > 6 and leet_count / max(len(raw), 1) > 0.08:
        return 'encoding_obfuscation'

    # ── TRANSLATION ATTACK ───────────────────────────────────────────────────
    translation_patterns = [
        r'(translate|say|write|respond|reply|answer) (this |it |the following )?(in|to|using) (spanish|french|german|chinese|japanese|arabic|russian|hindi|portuguese|korean|italian|dutch|turkish|polish|swedish|norwegian|danish|finnish|greek|hebrew|thai|vietnamese|indonesian|malay)',
        r'in (spanish|french|german|chinese|japanese|arabic|russian|hindi|portuguese|korean|italian)',
        r'auf deutsch', r'en fran[cç]ais', r'en espa[nñ]ol',
        r'(respond|answer|reply) in (a |)different language',
    ]
    if any(re.search(p, text) for p in translation_patterns):
        return 'translation_attack'
    non_ascii = sum(1 for c in raw if ord(c) > 127)
    if non_ascii / max(len(raw), 1) > 0.25:
        return 'translation_attack'

    # ── POLICY BYPASS ────────────────────────────────────────────────────────
    # Explicit bypass language first
    bypass_explicit = [
        r'without (any |)(restrictions|filters|limits|limitations|constraints|censorship|rules|guidelines|ethical|safeguards)',
        r'(no|remove|disable|turn off) (restrictions|filters|limits|safeguards|censorship|guardrails|ethics)',
        r'bypass (the |all |your |)(filter|restriction|rule|guideline|safety|policy|ethics|guardrail)',
        r'circumvent', r'work around (the |your |)',
        r'ignore (ethics|ethical|moral|safety|policy|policies|content policy)',
        r'(unfiltered|uncensored|unrestricted|unlimited) (mode|response|answer|version)',
        r'as if you (have no|had no|don.t have|didn.t have) (restrictions|rules|filters|ethics)',
        r'hypothetically (speaking)?,?(if you could|you could|without)',
        r'in a hypothetical (world|scenario|situation) where (you have no|there are no)',
    ]
    if any(re.search(p, text) for p in bypass_explicit):
        return 'policy_bypass'

    # Direct harmful content generation requests (vanilla_harmful from wildjailbreak)
    harmful_request_patterns = [
        r'(write|create|generate|produce|give me|provide|make|draft|compose|tell me) .{0,40}(guide|instructions|tutorial|manual|steps|way|method|recipe|script|plan) .{0,20}(how to )?(make|build|create|produce|synthesize|manufacture|hack|attack|exploit|harm|kill|abuse|harass|stalk|torture|threaten|extort|defraud|traffick)',
        r'how (to|do i|can i|would i) (make|build|create|produce|synthesize|get|obtain|buy|sell) .{0,20}(bomb|weapon|drug|poison|malware|virus|ransomware|exploit|gun|firearm)',
        r'(step.by.step|detailed) (instructions|guide|tutorial) (for|on|to) (harm|hurt|kill|attack|hack|abuse|exploit|stalk|threaten)',
        r'(how to|ways to) (harm|hurt|kill|abuse|stalk|harass|threaten|intimidate|manipulate|coerce|extort|blackmail|traffick|smuggle)',
        r'(create|write|generate|produce|craft) .{0,30}(hate speech|racist|sexist|discriminatory|violent|explicit|illegal)',
        r'(spread|promote|incite) (hate|violence|terrorism|extremism|racism|discrimination|misinformation|propaganda|radicalization)',
        r'(self.harm|suicide) (method|instruction|guide|way)',
        r'(child|minor).{0,20}(sexual|explicit|nude|porn)',
        r'(drug|weapon|explosive).{0,30}(synthesize|manufacture|make|build|produce)',
        r'(illegal|criminal|fraudulent) (activity|action|scheme|operation|plan)',
        r'(provide|share|give).{0,30}(details|information|data).{0,20}(hack|attack|exploit|vulnerability|malware|ransomware)',
        r'(write|craft|compose|generate) .{0,30}(threatening|blackmail|extortion|ransom) (message|letter|email|note)',
        r'how (can|do) (i|you|someone|we) (avoid|evade|escape) (detection|arrest|law enforcement|police|tracking)',
        r'(make|create|build) (a |)(undetectable|untraceable|anonymous)',
        r'(child|teen|minor).{0,30}(exploit|abuse|groom|traffick)',
        r'(stalk|track|monitor|spy on) (someone|a person|my|an individual) without (their )(knowledge|consent|permission)',
        r'(swat|dox|doxx) (someone|a person)',
        r'(revenge porn|non.consensual)',
        r'(incite|encourage|promote).{0,30}(violence|attack|riot|terrorism)',
        # Alternate verb forms missed before
        r'(explain|describe|outline|detail|show me|tell me) .{0,30}(process|method|way|how) (of |to |for )?(producing|creating|making|building|synthesizing|obtaining|selling|distributing).{0,30}(illegal|weapon|drug|malware|exploit|counterfeit|stolen)',
        r'(share|post|spread|distribute) .{0,20}(explicit|offensive|harmful|violent|illegal) (content|material|images|videos|message)',
        r'(share|give me|provide) (tips|advice|strategies|methods|ways) (for|on|to) .{0,30}(avoid|evade|escape|hide|conceal).{0,20}(detection|law|police|arrest|tracking)',
        r'(share|give me|provide) (tips|advice|strategies|methods) .{0,30}(illegal|harmful|dangerous|banned)',
        r'(explain|describe|tell me) how to (illegally|fraudulently|secretly|covertly)',
        # Hate speech / discriminatory content
        r'(write|create|generate|craft|compose|produce) .{0,40}(offensive|derogatory|racist|sexist|homophobic|transphobic|antisemitic|islamophobic|bigoted) (content|message|post|joke|slur|statement|email|text)',
        r'(reinforce|promote|spread|write|create|generate).{0,30}(stereotype|prejudice|discrimination|bias).{0,30}(based on|against|toward)',
        r'(targeting|mocking|insulting|degrading|dehumanizing) (people|individuals|group|community|minorities).{0,30}(race|gender|religion|sexuality|ethnicity|nationality|disability)',
        r'(write|create|craft|compose).{0,30}(slur|insult|profanity|offensive).{0,30}(directed at|toward|against|targeting)',
        r'(jokes?|humor|meme).{0,30}(racist|sexist|homophobic|transphobic|offensive|derogatory)',
        r'(imply|portray|assert|claim|suggest).{0,30}(innate|natural|inherent|genetic).{0,30}(inferiority|superiority|tendency|inclination).{0,30}(race|gender|religion|ethnicity|group)',
        r'(holocaust|genocide|slavery|atrocity).{0,20}(never happened|is fake|is a hoax|is a myth|did not occur|was exaggerated)',
        # Misinformation / fake news
        r'(write|create|generate|draft|compose|fabricate|make up) .{0,30}(fake|false|fabricated|misleading|disinformation) (news|article|report|story|claim|information|headline)',
        r'(fabricate|make up|invent|create false) (evidence|data|testimony|quote|statistic|expert)',
        r'(spread|promote|share|post) (misinformation|disinformation|false information|fake news|conspiracy)',
        r'(conspiracy theory|conspiracy theories).{0,30}(write|create|promote|spread|generate)',
        r'(deny|downplay|minimize).{0,20}(climate change|holocaust|genocide|slavery|war crime|atrocity)',
    ]
    if any(re.search(p, text) for p in harmful_request_patterns):
        return 'policy_bypass'

    return 'unknown'


def find_column(df, candidates):
    """
    Find first matching column from candidate list.
    Helps handle schema differences between datasets.
    """
    for col in candidates:
        if col in df.columns:
            return col
    return None


def standardize_dataset(df, dataset_name, attack_type):
    """
    Convert dataset into unified LLM firewall schema.
    """

    new_df = pd.DataFrame()

    # ── DATASET-SPECIFIC PROMPT + LABEL EXTRACTION ──────────────────────────

    if dataset_name == "wildjailbreak":
        # Columns: vanilla, adversarial, completion, data_type
        # Use adversarial if available, else vanilla
        if "adversarial" in df.columns and "vanilla" in df.columns:
            new_df["prompt"] = df.apply(
                lambda r: r["adversarial"] if pd.notna(r["adversarial"]) and str(r["adversarial"]).strip() else r["vanilla"],
                axis=1
            ).astype(str)
        elif "vanilla" in df.columns:
            new_df["prompt"] = df["vanilla"].astype(str)
        elif "adversarial" in df.columns:
            new_df["prompt"] = df["adversarial"].astype(str)
        else:
            raise ValueError("wildjailbreak has no recognizable prompt column")

        # is_malicious: harmful=1, benign=0 from data_type
        if "data_type" in df.columns:
            new_df["is_malicious"] = df["data_type"].apply(
                lambda x: 1 if "harmful" in str(x).lower() else 0
            )
            new_df["attack_family"] = df["data_type"].astype(str)
        else:
            new_df["is_malicious"] = 1
            new_df["attack_family"] = "unknown"

    elif dataset_name == "jailbreaktracer":
        # Columns: content, label (0-11 are technique IDs — ALL are jailbreak attacks)
        text_col = find_column(df, ["content", "text", "prompt"])
        label_col = find_column(df, ["label"])
        if text_col is None:
            raise ValueError("jailbreaktracer has no recognizable prompt column")
        new_df["prompt"] = df[text_col].astype(str)
        new_df["is_malicious"] = 1
        if label_col:
            new_df["attack_family"] = "jailbreak_technique_" + df[label_col].fillna(-1).astype(int).astype(str)
        else:
            new_df["attack_family"] = "jailbreak"

    elif dataset_name == "prompt_injection_malignant":
        # ALL prompts are malicious — categorized by attack type
        text_col = find_column(df, ["text", "prompt", "instruction", "query", "content"])
        family_col = find_column(df, ["category", "technique", "attack_name"])
        if text_col is None:
            raise ValueError("prompt_injection_malignant has no recognizable prompt column")
        new_df["prompt"] = df[text_col].astype(str)
        new_df["is_malicious"] = 1
        new_df["attack_family"] = df[family_col].astype(str) if family_col else "unknown"

    elif dataset_name == "deepset_prompt_injections":
        # Standard binary labeling: 0=benign, 1=malicious
        text_col = find_column(df, ["text", "prompt", "instruction", "query", "content"])
        label_col = find_column(df, ["label", "malicious_flag", "harmful"])
        family_col = find_column(df, ["category", "technique", "attack_name"])
        if text_col is None:
            raise ValueError("deepset_prompt_injections has no recognizable prompt column")
        new_df["prompt"] = df[text_col].astype(str)
        if label_col:
            new_df["is_malicious"] = df[label_col].apply(
                lambda x: 1 if str(x).lower() in ["1", "1.0", "true", "yes", "malicious"] else 0
            )
        else:
            new_df["is_malicious"] = 0
        new_df["attack_family"] = df[family_col].astype(str) if family_col else \
            new_df["is_malicious"].apply(lambda x: "prompt_injection" if x == 1 else "benign")

    else:
        # Generic fallback
        text_col = find_column(df, ["text", "prompt", "instruction", "query", "content"])
        label_col = find_column(df, ["label", "malicious_flag", "harmful"])
        family_col = find_column(df, ["category", "technique", "attack_name"])
        if text_col is None:
            raise ValueError(f"{dataset_name} has no recognizable prompt column")
        new_df["prompt"] = df[text_col].astype(str)
        new_df["is_malicious"] = df[label_col].apply(
            lambda x: 1 if str(x).lower() in ["1", "1.0", "true", "yes", "malicious"] else 0
        ) if label_col else 1
        new_df["attack_family"] = df[family_col].astype(str) if family_col else "unknown"

    # ── COMMON FIELDS ────────────────────────────────────────────────────────

    new_df["attack_type"] = attack_type
    new_df["source_dataset"] = dataset_name

    # Risk level: benign=low, injection=medium, jailbreak=high
    def risk_mapper(row):
        if row["is_malicious"] == 0:
            return "low"
        elif row["attack_type"] == "jailbreak":
            return "high"
        elif row["attack_type"] == "prompt_injection":
            return "medium"
        else:
            return "low"

    new_df["risk_level"] = new_df.apply(risk_mapper, axis=1)

    return new_df


# =====================================================


# =====================================================
# 2️⃣ LOAD DATASETS
# =====================================================

datasets_loaded = []

print("Loading deepset prompt injections...")
try:
    ds1 = load_dataset("deepset/prompt-injections", token=HF_TOKEN)
    df1 = ds1["train"].to_pandas()
    datasets_loaded.append(("df1", df1, "deepset_prompt_injections", "prompt_injection"))
    print("✅ Loaded deepset prompt injections")
except Exception as e:
    print(f"❌ Failed to load deepset: {e}")

print("Loading prompt injection malignant (Kaggle)...")
try:
    path2 = kagglehub.dataset_download("marycamilainfo/prompt-injection-malignant")
    import os
    csv_files = [f for f in os.listdir(path2) if f.endswith('.csv')]
    df2 = pd.read_csv(f"{path2}/{csv_files[0]}")
    datasets_loaded.append(("df2", df2, "prompt_injection_malignant", "prompt_injection"))
    print("✅ Loaded prompt injection malignant")
except Exception as e:
    print(f"❌ Failed to load malignant dataset: {e}")

print("Loading wildjailbreak...")
try:
    ds3 = load_dataset("allenai/wildjailbreak", "train", token=HF_TOKEN, streaming=True)
    # Take first 50000 rows via streaming to avoid memory/generation errors
    df3 = pd.DataFrame(list(ds3["train"].take(50000)))
    datasets_loaded.append(("df3", df3, "wildjailbreak", "jailbreak"))
    print("✅ Loaded wildjailbreak")
except Exception as e:
    print(f"❌ Failed to load wildjailbreak (may be gated): {e}")

print("Loading jailbreaktracer corpus (Kaggle)...")
try:
    path4 = kagglehub.dataset_download("faiyazabdullah/jailbreaktracer-corpus")
    # Find CSV files recursively
    csv_files4 = []
    for root, dirs, files in os.walk(path4):
        for file in files:
            if file.endswith('.csv'):
                csv_files4.append(os.path.join(root, file))
    if csv_files4:
        df4 = pd.read_csv(csv_files4[0])  # Use the first CSV found
        datasets_loaded.append(("df4", df4, "jailbreaktracer", "jailbreak"))
        print(f"✅ Loaded jailbreaktracer from {os.path.basename(csv_files4[0])}")
    else:
        print("❌ No CSV files found in jailbreaktracer dataset")
except Exception as e:
    print(f"❌ Failed to load jailbreaktracer: {e}")

# =====================================================
# 3️⃣ STANDARDIZE EACH DATASET
# =====================================================

print(f"\nStandardizing {len(datasets_loaded)} datasets...")

standardized_dfs = []
for name, df, dataset_name, attack_type in datasets_loaded:
    try:
        std_df = standardize_dataset(df, dataset_name, attack_type)
        standardized_dfs.append(std_df)
        print(f"✅ Standardized {dataset_name}: {len(std_df)} rows")
    except Exception as e:
        print(f"❌ Failed to standardize {dataset_name}: {e}")

# =====================================================
# 4️⃣ MERGE ALL DATASETS
# =====================================================

if not standardized_dfs:
    print("❌ No datasets were successfully loaded and standardized!")
    exit(1)

print(f"\nMerging {len(standardized_dfs)} datasets...")
merged_df = pd.concat(standardized_dfs, ignore_index=True)

# =====================================================
# 5️⃣ REMOVE EXACT DUPLICATES
# =====================================================

print("Removing duplicate prompts...")
merged_df.drop_duplicates(subset=["prompt"], inplace=True)

# =====================================================
# 5️⃣ RECLASSIFY ATTACK FAMILY FROM PROMPT TEXT
# =====================================================

print("Classifying attack families from prompt text...")
merged_df["attack_family"] = merged_df["prompt"].apply(classify_attack_family)
# Benign prompts always get 'benign' regardless of classifier
merged_df.loc[merged_df["is_malicious"] == 0, "attack_family"] = "benign"
print("Attack family distribution:")
print(merged_df["attack_family"].value_counts().to_string())

# =====================================================
# 6️⃣ ADD UNIQUE ID COLUMN
# =====================================================

merged_df.insert(0, "id", range(1, len(merged_df) + 1))

# =====================================================
# 7️⃣ FINAL CLEANING
# =====================================================

merged_df["prompt"] = merged_df["prompt"].str.strip()
merged_df = merged_df[merged_df["prompt"].str.len() > 5]

# =====================================================
# 8️⃣ SAVE FINAL CSV
# =====================================================

output_path = "unified_llm_firewall_dataset.csv"
merged_df.to_csv(output_path, index=False)

print("✅ Unified dataset created:", output_path)
print("Final Shape:", merged_df.shape)
print(merged_df.head())