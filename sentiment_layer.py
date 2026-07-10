"""
sentiment_layer.py
==================
sentiment-detector Sentiment Analysis Layer

CURRENT STATE: Section 5.
"""

import json
import os
from transformers import pipeline as hf_pipeline

# ─────────────────────────────────────────────────────────────
# SECTION 1 - Load the Config file
# ─────────────────────────────────────────────────────────────

#Function to load the config file and return it into a dict:-
def load_config(path: str = "config.json") -> dict:
    """
    Eg:
        CONFIG["model"]["active"]          → "goemotions"
        CONFIG["safety"]["patterns"]       → ["kill myself", ...]
        CONFIG["sentiment-detector_emotions"]           → {"anger": "...", ...}
    """

    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)  #Get absolute path.
    with open(config_path, "r", encoding="utf-8") as f:  #Opem the file to read.
        return json.load(f)  #Load the JSON file and return as dict.


CONFIG = load_config()  #Call the function to load the config file.
SOURCE = CONFIG["source_labels"]  #Get the source labels from the config file.



# ─────────────────────────────────────────────────────────────
# SECTION 2 - SAFETY LAYER
# ─────────────────────────────────────────────────────────────

#Function to check the safety of the text:-
def check_safety(message: str) -> dict:

    text = message.lower().strip()  #Take the user message and make into lower the case and remove the whitespaces.

    #Load the patterns and responses from the config file:-
    patterns = CONFIG["safety"]["patterns"]  #GO to the Safety and fetch the Patterns.
    response = CONFIG["safety"]["response"]  #GO to the safety and fetch the Responses.

    #Check each 'SAFETY WORD' in the list of Patterns:-
    for pattern in patterns:
        if pattern.lower() in text:
            #If the pattern is found, then make the bool True and return the Response:-
            return {
                "safety_triggered": True,  #Make it True.
                "safety_response": response  #Return the response from the config file.
            }

    #If SAFETY WORD is not found, then make the bool False and return None (Continue with normal flow):- 
    return {
        "safety_triggered": False,  #Make it False.
        "safety_response": None  #Return None.
    }


# ─────────────────────────────────────────────────────────────
# SECTION 3 - PRE-TRAINED MODEL (GoEmotions) [NOTE: Swappable]
# ─────────────────────────────────────────────────────────────

# If our custom module is already "high" confidence, we skip this entirely.
#
# Doing lazy_loading of the model - we only load it the first time we need it, not at startup.

#   1. The tokeniser - breaks text into tokens the model understands
#   2. The model - processes tokens and produces scores
#   3. The output formatter - turns raw numbers into readable results

#Lazy loading variable to store the model pipeline once it's loaded:-
MODEL_PIPELINE = None #Pipline to store the model and tokeniser once loaded, so we can reuse it without loading again.

#Function to get the active model from the config file:-
def get_active_model_config() -> dict:
    active_key = CONFIG["active_model"]
    return CONFIG["available_models"][active_key]


#Function to load the model:-
def load_model():
    
    global MODEL_PIPELINE  #Use the global variable to store the loaded model pipeline.

    active_pre_train_model = get_active_model_config()  #Call the function to get the active Pre-train model.

    model_name = active_pre_train_model["name"]  #Get the model name.
    max_length = active_pre_train_model.get("max_input_length", 512)
    print(f"MODEL - {model_name} loading...") 

    try:
        MODEL_PIPELINE = hf_pipeline(
            task="text-classification",  #We want to classify the text into emotion categories.
            model=model_name,
            top_k=None,  #Give us scores for ALL 28 labels, not just the top one.
            truncation=True,
            max_length=max_length
        )
        print(f"[Model] Ready.")  #NOTE: Notify that model is ready to use.
    except Exception as e:
        print(f"[Model] Could not load - {e}")
        print(f"  [Model] Run 'python sentiment_layer.py' in VS Code with internet access.")
        MODEL_PIPELINE = "unavailable"  #Set to "unavailable" so we know not to try again this session.


#Function to run the model and map results to sentiment-detector emotions:-
def run_model(message: str, context: list = None) -> dict:
    """
    Takes:   message (str) - the user's message
             context (list, optional) - previous conversation turns, most recent last
                                  e.g. ["I've been trying so hard", "nothing changes"]
                                  Prepended to message so model reads full context.   


    Returns: {
        "emotion":    "anxiety",
        "confidence": "high",
        "top_score":  0.72,
        "source":     "pre_train_model",
        "all_scores": {"anxiety": 0.72, "sadness": 0.18, ...}
    }

    CONTEXT WINDOW:
        Without context: "yeah" -> neutral (model has no signal)
        With context:
            context = ["I think I should just give up on us"]
            "yeah" → sadness (context makes it clear)
        The model reads the whole input sequence so context helps
        on short or ambiguous messages common in WhatsApp.

    HOW THE MAPPING WORKS:
        Fine-tuned model outputs sentiment-detector labels directly.
        sentiment-detector_finetuned_map is an identity map (label -> same label).
        No summing needed - each label maps uniquely to itself.

    """

    #Load the model if this is the first time we're calling it:-
    if MODEL_PIPELINE is None:
        load_model()  #Call the function to load the model if it hasn't been loaded yet.

    #If the model failed to load (eg. No Internet), return uncertain
    if MODEL_PIPELINE == "unavailable":
        return {
            "emotion":    "uncertain",
            "confidence": "uncertain",
            "top_score":  0.0,
            "source":     "model_unavailable",
            "all_scores": {}
        }
    

    # Build input text - prepend context if provided
    if context and len(context) > 0:
        # Take last 2 turns as context (keeps within max_length=64 budget)
        ctx_str = " [SEP] ".join(str(c) for c in context[-2:])
        input_text = f"{ctx_str} [SEP] {message}"
    else:
        input_text = message

    # Step 1: Run the message through the model to get raw GoEmotions scores:-
    raw_results = MODEL_PIPELINE(input_text)[0]


    # Step 2: Load the mapping from config (eg. "joy" -> "positive", "nervousness" -> "anxiety"):-
    active = get_active_model_config()
    label_map = CONFIG[active["label_map_key"]]


    # Step 3: Creates a scoreboard starting at zero for every sentiment-detector emotion (eg. sentiment-detector_scores = { "anger": 0.0, "sadness": 0.0, .. ):-
    sentiment_detector_scores = {
        emotion: 0.0  #Default score of 0.0 for each sentiment-detector emotion.
        for emotion in CONFIG["sentiment-detector_emotions"]  #Our Custom sentiment-detector emotions are defined in the config file.
        if not emotion.startswith("_")  #Igonore the comments.
    }

    # These are system/post-processed labels - not predicted by the model
    sentiment_detector_scores.pop("uncertain", None)
    sentiment_detector_scores.pop("hopelessness", None)


    ## Step 4: Loop through each raw result from the model and and fill the scoreboard:-
    for item in raw_results:
        model_label = item["label"]   #eg. "grief"
        model_score = item["score"]   #eg. 0.42
        sentiment_detector_label = label_map.get(model_label, "neutral")  #eg. "sadness"
        if sentiment_detector_label in sentiment_detector_scores:
            sentiment_detector_scores[sentiment_detector_label] += model_score  #Add this score to the total for the mapped sentiment-detector emotion (eg.  += 0.42).

    #Step 5: Find the winning sentiment-detector emotion:-
    best_emotion = max(sentiment_detector_scores, key=sentiment_detector_scores.get)  #Find the emotion with the highest combined score (eg. Sadness -> 0.42).
    best_score = sentiment_detector_scores[best_emotion]  #Get the score for the winning emotion (eg. 0.42).

    # Step 6: Apply confidence thresholds from config
    # Example:
    #   "I just don't know how to explain what I'm feeling"
    #   GoEmotion "confusion" scores 0.97 -> maps to sentiment-detector "confusion"
    #   top_single_score = 0.97 -> above 0.60 threshold -> `HIGH confidence`
    
    thresholds  = CONFIG["confidence_thresholds"]
    
    #Find the score of the single highest GoEmotions label (not the combined sentiment-detector score) to determine confidence.
    top_single_score = best_score  # 0.97 

    if top_single_score >= thresholds["high"]:
        confidence = "high"
    elif top_single_score >= thresholds["low"]:
        confidence = "low"
    else:
        confidence = "uncertain"
        best_emotion = "uncertain"


    return {
        "emotion":    best_emotion,
        "confidence": confidence,
        "top_score":  round(best_score, 4),
        "source":     SOURCE["pre_train_model"],
        "all_scores": {
            k: round(v, 4)
            for k, v in sorted(sentiment_detector_scores.items(), key=lambda x: -x[1])
            if v > 0.01   #only show emotions with a meaningful score
        }
    }


# ─────────────────────────────────────────────────────────────
# SECTION 3b - HOPELESSNESS POST-PROCESSING
# ─────────────────────────────────────────────────────────────

#Function to check for hopelessness patterns in the message and upgrade the emotion label if needed:-
def check_hopelessness(message: str, emotion: str) -> str:
    """
    Takes:
        message  (str) - raw user message
        emotion  (str) - model's predicted emotion

    Returns:
        str - "hopelessness" if patterns found, original emotion otherwise

    Examples:
        "I've given up, nothing ever changes"
            -> model: sadness -> post-process: hopelessness

        "I'm so sad about what happened"
            -> model: sadness -> post-process: sadness (no keyword)

        "I'm so angry at him"
            -> model: anger -> post-process: anger (wrong emotion, skip)
    """
    #Only apply to sadness or neutral or frustration or anxiety - other emotions are not hopelessness
    if emotion not in ("sadness", "neutral", "frustration", "anxiety"):
        return emotion

    text = message.lower()
    keywords = CONFIG.get("hopelessness_keywords", [])  #Get the list of hopelessness keywords from the config file.

    for keyword in keywords:
        if keyword.lower() in text:
            return "hopelessness"

    return emotion


#Function to run the full emotion detection pipeline, including model prediction and hopelessness post-processing:-
def detect_emotion(message: str, context: list = None) -> dict:
    """
    Takes:
        message  (str) - current user message
        context  (list, optional) - previous conversation turns

    Returns:
        Same dict as run_model(), +:
        "raw_emotion": the model's original prediction before post-processing
        "hopelessness_detected": True if post-processing upgraded the label

    Example:
        detect_emotion("I've given up, nothing will ever change")
        {
            "emotion":              "hopelessness",
            "raw_emotion":          "sadness",
            "hopelessness_detected": True,
            "confidence":           "high",
            ...
        }
    """

    use_context = CONFIG.get("use_context_window", True)  #Check if the context window is True in the config file.
    effective_context = context if use_context else None  #Use the provided context if the context window is True, otherwise ignore context and pass None to the model.
    
    result = run_model(message, context=effective_context)  #Call the function to run the model and get the initial emotion prediction.
    raw_emotion = result["emotion"]  #Store the raw emotion before post-processing so we can compare later.

    #Apply hopelessness post-processing:-
    final_emotion = check_hopelessness(message, raw_emotion)  #Call the function to check for hopelessness patterns and get the final emotion label.

    result["raw_emotion"] = raw_emotion  #Add the raw emotion to the result dict so we can see it in the output.
    result["hopelessness_detected"] = (final_emotion == "hopelessness")  #Add a bool to the result dict indicating whether hopelessness was detected (True if final emotion is hopelessness, False otherwise).
    result["emotion"] = final_emotion  #Update the emotion in the result dict to the final emotion after post-processing.

    return result

# ─────────────────────────────────────────────────────────────
# SECTION 5 - PROMPT SIGNAL BUILDER
# ─────────────────────────────────────────────────────────────

# Takes the final result from the Combiner (Section 5) and formats it into a block of text.

# What ChatGPT receives (example):
#
#   [EMOTION SIGNAL - pre-computed]
#   ------------------------------------------------------------
#   Emotion       : anger
#   Confidence    : high
#   Intensity     : medium
#   Needs review  : False
#   Source        : our_custom_module
#   Reasoning     : Our Custom module was high confidence (anger)
#   ------------------------------------------------------------
#   The user is feeling anger. Lead with validation - acknowledge their frustration before anything else.
#   ------------------------------------------------------------

#Function to build the prompt signal:-
def build_prompt_signal(model_result: dict) -> str:

    #-- Step 1: Pull values out from model result ------
    emotion = model_result["emotion"]
    confidence = model_result["confidence"]
    source = model_result["source"]

    #---Step 2: Get the coaching instruction for this specific emotion ---
    instructions = CONFIG["coaching_instructions"]  #Get the coaching instructions from the config file.
    coaching_instruction = instructions.get(emotion, instructions["uncertain"])  #Get the instruction for this emotion, otherwise 'uncertain' if emotion not found.

    #----Step 3: Fill in the template from config----
    template = CONFIG["prompt_template"]["template"]  #Get the prompt template from the config file.
    signal = template.format(  #Add the values into the template to create the final signal string.
        emotion = emotion,
        confidence = confidence,
        source = source,
        coaching_instruction = coaching_instruction,
    )

    return signal


# ─────────────────────────────────────────────────────────────
# SECTION 6 - INTERACTIVE MODE
# ─────────────────────────────────────────────────────────────
#
# Design:
#   1. Safety check -> immediate response if triggered
#   2. Custom module -> keyword + negation + intensity
#   3. Pre-train model -> only if custom module is low/uncertain
#   4. Combiner -> merges both signals
#   5. Prompt signal -> what LLM would receive
#   6. Feedback -> was this correct?


#Function to run the full pipeline:-
def run_interactive():

    #Get vaild emotion labels from config file:-
    VALID_EMOTIONS = [
        e for e in CONFIG["sentiment-detector_emotions"].keys()
        if not e.startswith("_")  #Ignore the comments.
    ]
    VALID_EMOTIONS.append("safety")  #Add 'Safety' as a valid emotion for feedback purposes, even though it's not a real emotion label.

    # -- Header --------------------------
    print("\n" + "╔" + "═" * 63 + "╗")
    print("║" + "     sentiment-detector SENTIMENT LAYER - INTERACTIVE MODE".center(63) + "║")
    print("╚" + "═" * 63 + "╝")
    print()
    print("Commands:")
    print("'clear'   -> reset conversation history")
    print("'context' -> toggle context window on/off")
    print("'quit'    -> exit")
    print()

    conversation_history = []   #Stores previous turns for context window.

    while True:
        use_context = CONFIG.get("use_context_window", True)  #Check if the context window is True in the config file.
        ctx_status  = "ON" if use_context else "OFF"
        ctx_count = len(conversation_history)  #Count how many previous turns are stored in the conversation history for context.

        print("─" * 65)
        print(f"  [Context window: {ctx_status}]  " 
            f"[History: {ctx_count} turn(s)]")
        
        try:
            user_input = input("Your message: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Exiting......")
            break

        if user_input.lower() == "clear":
            conversation_history = []
            print("Conversation history cleared.\n")
            continue

        if user_input.lower() == "context":
            current = CONFIG.get("use_context_window", True)  #Get the current state of the context window from the config file.
            CONFIG["use_context_window"] = not current  #Toggle the context window state in the config file (True -> False, False -> True).
            new_state = "ON" if CONFIG["use_context_window"] else "OFF"
            print(f"Context window toggled: {new_state}\n")  #Print the new state of the context window after toggling.
            continue
        
        
        if not user_input:
            continue

        print()

        # --- Step 1: Safety check ---------------------
        safety = check_safety(user_input)  #Call the function to check for safety issues in the user input.
        if safety["safety_triggered"]:
            print(f" Safety Check TRIGGERED")
            print(f"\n  {'-' * 55}")
            print(f"  {safety['safety_response']}")
            print(f"  {'-' * 55}")
            conversation_history.append(user_input)  #Store this message in history for context window, even though it's a safety trigger.
            continue

        print(f"Safety Check - Cleared!!\n")  #Print safety cleared if safety check passed.

        # ---- Step 2: Emotion detection (model + post-processing)-------------  
        result = detect_emotion(user_input, context=conversation_history)  #Call the function to detect the emotion.

        #Show model results:-
        print(f"Emotion Model:  Emotion: {result['raw_emotion']} ({result['confidence']}) | score: {result['top_score']}")
        if result["all_scores"]:
            print(f"All scores: {result['all_scores']}")

        
        #Show post-processing result if it changed anything:-
        if result["hopelessness_detected"]:
            print(f"Post-processing - hopelessness detected -> overrides sadness/neutral")
        else:
            print(f"Post-processing - No hopelessness patterns found!!")

        print(f"Final emotion:  Emotion: {result['emotion']} ({result['confidence']})")


        # --- Step 5: Prompt signal -----------
        signal = build_prompt_signal(result)  #Call the function to build the prompt signal.
        print(f"\nLLM Injection")
        for line in signal.split("\n"):
            print(f"{line:<55}")
        
        #Store this message in history for context window
        conversation_history.append(user_input)

        print()


# ─────────────────────────────────────────────────────────────
# ENTRY POINT - run directly: python sentiment_layer.py
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

# -- Interactive mode -----------
# ---- Menu -----------------
    print("=" * 65)
    print("  WHAT WOULD YOU LIKE TO DO?")
    print("=" * 65)
    print()
    print("[1] Interactive mode")
    print("[2] Exit")
    print()

    try:
        choice = input("Your choice (1 / 2 ): ").strip()
    except (EOFError, KeyboardInterrupt):
        choice = "3"

    if choice == "1":
        run_interactive()
    else:
        print("Exiting...")