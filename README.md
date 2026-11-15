# AI-Based Smart Crop Recommendation and Organic Farming Guidance System

A Python / Streamlit decision-support application (college AI/ML project) that recommends suitable crops from soil and
climate conditions, personalises the ranking to the farmer's situation, explains the result with SHAP, and provides
organic-farming and organic-fertilizer guidance.

> **Model probability is not a guarantee of crop success or yield.** It states how strongly the input resembles the crop
> classes in the training data. Nothing in this project is an agronomic prescription - confirm with local agricultural
> extension (KVK / state agricultural university).

## Languages and interface
The whole app can be switched between **English, ಕನ್ನಡ (Kannada) and हिन्दी (Hindi)** with the language selector at the top of the sidebar; inputs and results are kept when you switch.
* **Screen text:** `data/i18n/ui_en.json`, `ui_kn.json`, `ui_hi.json` (one key per label; a test checks that all three have identical keys and format placeholders).
* **Crop guidance:** the English knowledge base (`data/knowledge_base/*.json`) stays the single source of truth; `data/i18n/kb_kn.json` and `kb_hi.json` map each English text to its translation (all 447 texts translated; a test enforces 100% coverage and that no dosage-like numbers were introduced). Anything not translated falls back to English instead of failing.
* **Not translated:** technical error details returned by external services (shown in English as a secondary "details" line under a translated message), the reports/metrics files, and the README.
* **Translation policy - real meanings, not word-for-word.** Where a native word exists and farmers use it, the app uses it (Hindi **पलवार** for mulching, **जाल** for trap, **आँकड़े** for data; Kannada **ಲಿಂಗಾಕರ್ಷಕ ಬಲೆ** for pheromone trap, **ಮಡಕಿ ಕಾಳು** for moth bean, **ಮೆಟ್ಟಿಲು ಬೇಸಾಯ** for terrace farming). An established loanword is kept only when it *is* the everyday word (compost, potash, coffee, browser). Bare acronyms are expanded (IPM -> *integrated pest management*, FAO -> *UN Food and Agriculture Organization*). Organism and product names (Rhizobium, urea) stay as names with their role beside them. Every choice is listed in `data/i18n/glossary.json` (45 terms + 22 crops, with "native" / "established loanword" marked) and automated tests (`tests/test_glossary.py`) stop the old transliterations from returning.
* **Still not verified by a native-speaking agricultural expert** (prepared by me, AI-assisted). Please have these checked first: Kannada ಲಿಂಗಾಕರ್ಷಕ ಬಲೆ, ಮಡಕಿ ಕಾಳು, ಮೆಟ್ಟಿಲು ಬೇಸಾಯ / ಮೆಟ್ಟಿಲು ಹಂತ (the word ತಾರಸಿ was avoided because it usually means a rooftop terrace), ಸೆಣಬು (names both jute and sunn hemp), ರಾಜ್ಮಾ (no separate everyday Kannada name), pest and disease names; Hindi grammar around आँकड़े / पलवार and the crop-protection terms.
* **Charts:** SHAP charts use Streamlit's native (browser-rendered) charts, so Kannada/Hindi labels display correctly; the English PNG reports in `reports/` are for documentation only.
* **Look and feel:** green theme (`.streamlit/config.toml`), hero banner, step pills, numbered section headers and result cards. This was verified with Streamlit's headless test harness and a real server start, but **not visually inspected in a browser** in the build sandbox. Kannada/Hindi text needs a system font that supports the script (present by default on current Windows, macOS, Android and most Linux desktops).

## Voice control (simple screen)
Farmers can **talk to the app and have the result read aloud**, in English, Kannada or Hindi.
* **Say your place** (first microphone): "Tumakuru", "my farm is in Mysore", "ತುಮಕೂರಿನಲ್ಲಿ", "मेरा खेत तुमकुरु में है". 50 Karnataka districts/major cities (names in all three scripts) are matched offline; any other place goes to the online search. If the farmer says a village *inside* a district ("Kunigal Tumakuru") the village is searched first, so the district town is not silently used instead. The best match is selected and the label is shown; a wrong guess can be changed from the list.
* **Say your answers** (second microphone), in one sentence or several: season (kharif / rabi / zaid), water ("rain only", "some irrigation", "plenty of water"), land ("two acres", "2.5 hectares", "डेढ़ एकड़", "ಒಂದೂವರೆ ಎಕರೆ"), a crop (all 22, with common synonyms), and **"show crops"** (ಬೆಳೆಗಳನ್ನು ತೋರಿಸಿ / फसलें दिखाओ) to run it. Saying **"yes"** confirms the shown place, and saying **"Kannada" / "Hindi" / "English"** switches the whole screen. Example: *"kharif, rain only, two acres, rice, show crops"* (the screen shows the example in the chosen language, and a test checks that each example really works).
* **Listen to the result**: a "🔊 Listen" button reads the top crops, sowing months, water need, whether the checks agree and the verdict on the farmer's own crop, in the chosen language, followed by "this is guidance, not a guarantee".
* Every control still works by tapping or typing. The page always shows **what it heard** and **what it understood**; speech that matches nothing gets help text and an example - it is never guessed.

How it works: the browser's built-in Web Speech API turns speech into text (`src/voice_component/index.html`, a small no-build Streamlit component); `src/voice_intents.py` turns the text into actions (plain Python); `src/voice.py` builds the read-aloud script and wraps the component. No API key, no model download, no extra Python packages.

**Please read - limits and privacy**
* Use **Google Chrome or Microsoft Edge** (Firefox does not offer speech recognition). Recognition needs **internet**.
* **Privacy:** in Chrome/Edge the browser sends the recorded audio to the browser vendor's speech service (Google / Microsoft) to be converted to text. The app itself does not record or store audio and receives only the text. Tell farmers before they use the microphone.
* **Read-aloud needs an installed voice for the language.** Hindi is usually present; Kannada voices are missing on some PCs (Android phones normally have one). If there is none, the app says so instead of reading Kannada with a wrong-language voice, and the text on screen has the same information.
* Speech recognition can mishear, especially noisy places, village names and Kannada word endings. Say the place name alone ("Tumakuru"), not inside a long sentence.
* Voice is on the **simple screen only**; the detailed screen is mouse/keyboard.

**What was and was not verified.** Verified by automated tests: the understanding of spoken sentences (English/Kannada/Hindi, numbers like "twenty five", "डेढ़", "ಒಂದೂವರೆ", digits in Devanagari/Kannada, synonyms, word endings, nonsense, ambiguous words), place matching, the read-aloud script (no emoji/placeholders, right language), the whole app driven by simulated speech in all three languages (place -> answers -> "show crops" -> language switch -> read-aloud button), and the browser component's JavaScript in a simulated browser (jsdom) with a fake microphone and fake speech synthesis (17 tests: handshake, language, results, every error path, sentence splitting incl. Hindi danda, no-voice message, HTML-injection safety). **Not verified:** a real microphone and real speech engines in a real browser (none exist in the build sandbox). A real Streamlit server was also started in the build sandbox, a genuine session was opened over its websocket, and it rendered both microphone components and served the component page (an automated test, `tests/test_voice_server_integration.py`). Please try it once in Chrome: tap the mic, allow the microphone, say "Tumakuru", then the example sentence, then press Listen, and tell me what happens. To run the browser-component tests yourself: `cd tests/js && npm install && npm test` (needs Node.js; they are skipped automatically otherwise).

## Terrace gardening (roof, terrace and balcony gardens)
**A dedicated Terrace gardening screen** (fourth option of the **Screen** selector) for growing vegetables, herbs, flowers and a few fruit plants in pots, grow bags and small raised beds on a roof, terrace or balcony - with the same two levels as the rest of the project. It is *not* the same as **terrace farming** (steps cut into hillsides for field crops); each screen says so.
* **Home gardeners & farmers (simple).** One page of big choices - sunlight (full / part of the day / mostly shade), the largest container you can use, how often you can water, how strong the roof is, when you want to start, your experience, and what you want to grow (optional) - and the plants **update at once** into **✅ Best to start with / 🟡 Possible / ⛔ Not now**. Each plant card shows container size, sun, water, time to harvest and difficulty, and a plain **"Why"** line (for example *needs more sun than your terrace gets*). Below: a six-step "How to start", tips for the kinds of plants shown, care for the current season (summer / monsoon / winter), mistakes to avoid, and a **🔊 Listen** button. A microphone takes a spoken description: *"full sun, large containers, water every day, leafy greens, beginner"* (also in Kannada and Hindi).
* **Students & experts (detailed).** Eight tabs: *Concept*; *Safety & structure*; *Containers & growing mix*; *Plants compared* (all 26 plants x sun, container, water, usual sowing seasons, harvest, difficulty); *How the plant fit is scored* (weights, thresholds and a what-if calculator with the component scores); *Watering, feeding & pests* (organic); *Seasonal care*; *Assumptions & limits* (with general references).
* **The 26 plants:** leafy: spinach, coriander, fenugreek, amaranth; herb: mint, tulsi, curryleaf, aloevera; fruit veg: tomato, chilli, brinjal, okra, capsicum; climber: cucumber, clusterbeans, ridgegourd, bottlegourd, bittergourd; root: radish, beetroot, carrot; fruit: lemon, pomegranate, papaya; flower: marigold, jasmine. Names are shown in English, Kannada and Hindi (for example ಪಾಲಕ್ ಸೊಪ್ಪು / पालक, ಬೆಂಡೆಕಾಯಿ / भिंडी).

**How a plant is scored** (`src/garden.py`, values in `config/garden_weights.yaml`): six component scores between 0 and 1, combined as a weighted average.

| component | share of the score | what it asks |
|---|---|---|
| sun | 25% | sunlight is the hardest thing to change on a roof |
| container | 20% | does the plant fit the largest container you can use (limited by the roof answer) |
| water | 15% | can you water as often as the plant needs |
| season | 15% | is it a good season to start |
| goal | 15% | is it what you want to grow |
| difficulty | 10% | is it too hard for your experience |

A plant is **Best to start with** at 0.8 or more and **Possible** at 0.55 or more; otherwise **Not now**. A **veto** also puts a plant under *Not now* whatever its total if its sun, container or water need cannot be met (a component at 0.15 or lower). Deliberate details: shade-tolerant plants (leafy greens, mint, roots) score best in *part-day* sun, because strong roof heat stresses them; more watering, space or experience never lowers a score for the other plants (property-tested over every combination).

**Roof safety is never judged by the app.** The roof answer only **limits the container size** (strong: no limit; not sure: up to large; weak or old: up to medium), the screen shows the safety warning whenever the roof is not confirmed strong, and the guide's first advice is always to ask a qualified engineer about the roof's strength and waterproofing.

**The guide** (`data/knowledge_base/terrace_garden.json`, English / Kannada / Hindi): safety and structure, containers, a light growing mix, watering, organic feeding, organic pest care, seasonal care, tips per plant type, common mistakes, advantages and limitations. It is **qualitative**: no weights, container dimensions, soil ratios or doses (a test checks that the text contains no numbers or units). Kannada uses ತಾರಸಿ ತೋಟ / ಮಾಳಿಗೆ and Hindi छत पर बागवानी (see `data/i18n/glossary.json`).

**Limits (please read).** The plant attributes (sun need, container class, water need, sowing seasons, harvest time, difficulty), the scoring tables and the weights are **configurable assumptions from general gardening knowledge - not measured, not reviewed by an expert**, and local climate and plant varieties change them. The model does not know your exact sun hours, wind, roof structure or local pests. Ask the local horticulture department or horticulture university for plants and methods that suit your area.

## Terrace farming (hill and sloping land)
**A dedicated Terrace farming screen** - the third option of the **Screen** selector, next to *Simple* and *Detailed* - with the same two levels as the rest of the project:
* **Farmers (simple).** Two questions: (1) *what is your land like?* (flat / gentle slope / steep hill with terraces / steep hill without terraces - tap, type or say it) and (2) *what time of the year is it?* (guessed from the date: before the rains, during heavy rain, after the rains, dry season). Then: a big **"Do this now"** checklist for that time of year, advice for your land type, the crops sorted into **✅ good / ⚠ needs care / ⛔ avoid for now**, the mistakes to avoid, a **🔊 Listen** button, and a button **"Find the best crops for this land"** that opens the crop screen with your land type already set.
* **Students & experts (detailed).** Seven tabs: *Concept*; *Types compared* (bench terraces, contour bunds and ridges, sowing along the contour, grass on bunds, drains); *Crop suitability* (all 22 crops x 4 land types as a colour table and chart, plus the three crop classes); *Seasonal calendar*; *Organic care*; *How slope enters the recommendation* (current normalised weights and a what-if calculator); *Assumptions & limits* (with general references).
The land type is shared by every screen, and everything is in English, Kannada and Hindi (tests cover all of it).

**How slope changes the crop recommendation.** A question about the land - *flat / gentle slope / steep hill with terraces / steep hill without terraces* - on both screens (tap, type, or say "steep hill with terraces", "ಮೆಟ್ಟಿಲು ಬೇಸಾಯ", "सीढ़ीदार खेती"). The answer changes three things:
1. **Crop fit.** Land slope is a new, configurable component of the farmer-fit score (`slope` in `config/ranking_weights.yaml`, weight 0.1). Each crop has a `slope_class` in `data/knowledge_base/crop_traits.json`; the scores below are **configurable domain assumptions, not measured facts** (many "sensitive" crops are grown on terraces in practice - they simply need more care). On flat land every crop scores 1.0, so nothing changes.

| crop class (examples) | flat | gentle | steep terraced | steep |
|---|---|---|---|---|
| slope tolerant | 1.0 | 1.0 | 1.0 | 0.8 |
| terrace friendly | 1.0 | 1.0 | 0.9 | 0.4 |
| slope sensitive | 1.0 | 0.7 | 0.6 | 0.2 |

   *slope tolerant* = tree/plantation crops (coffee, apple, orange, mango); *terrace friendly* = rice, banana, grapes, pomegranate, pigeon pea, kidney beans, papaya, coconut; *slope sensitive* = annual row crops (maize, cotton, pulses, melons, jute, lentil).
2. **Tags and verdicts.** On the simple screen each crop card shows *Suits your land / Needs care on a slope / Not advised on this slope*, a crop you name gets the same note, and the read-aloud script mentions it.
3. **A terrace guide** (`data/knowledge_base/terrace_farming.json`, shown in English / Kannada / Hindi on both screens, opened automatically for sloping land): what terrace farming is and why; kinds of terraces and slope protection (bench terraces, contour bunds and ridges, sowing along the contour and strip cropping, grass on bunds and side walls, drains and safe outlets); basic rules; advice for your land type and for the crop types shown; what to do before the rains, during heavy rain, after the rains and in the dry season; organic care on terraces; common mistakes; advantages and limitations.

**Limits (please read).** The guide is **qualitative and unreviewed by an expert**: it deliberately gives *no* slope percentages, spacings, dimensions or costs (a test checks that the text contains no numbers), because terrace design depends on slope, soil, rainfall and local rules - the app tells the farmer to ask the local agriculture / soil-conservation officer before building or changing terraces. The slope classes and scores are assumptions. The ML model and the FAO suitability engine do **not** know about slope; slope only changes the farmer-fit ordering and the advice.

## Four screens: Simple (default), Terrace farming, Terrace gardening and Detailed
**Simple screen (for farmers).** Three questions, one button, no jargon: (1) where is your farm - type the village/town or use the phone location; (2) season, how much water you have, land size and, if you like, a crop you already have in mind; (3) an optional soil test. You get the **top 3 crops** as large cards - a 1-5 star fit for your farm, the **best months to sow**, water need, a plain tag saying whether **two independent checks agree**, and a "what to do" box (organic and normal fertilizers, and what to do if heavy rain, low rain or great heat comes). A crop you name gets a plain verdict (good choice / possible, needs care / not suitable now) with the main problem. No probabilities, charts or technical terms appear. Everything is in English, Kannada or Hindi.
**Detailed screen (for students/experts).** The full technical screen: probabilities, farmer-fit components, SHAP charts, FAO reference table, reports. Switch with the **Screen** selector in the sidebar; the language choice is shared.

How the simple screen decides (all in `src/simple_flow.py`, settings in `config/ranking_weights.yaml`):
1. Typical season weather for the place comes from NASA POWER (no key). If it is unreachable, real current weather + rainfall history from Open-Meteo are used (marked "approximate", no sowing months); if that fails too, the farmer types the weather in a small box. Nothing is ever invented.
2. The **machine-learning model** (soil optional - the richest of the four input modes the inputs allow) scores all 22 crops.
3. The **FAO-style suitability engine** (`src/suitability.py`) scores all 22 crops from FAO EcoCrop requirement ranges and the monthly climate: temperature = the worst month of the crop's growing cycle, rainfall = FAO's annual thresholds converted to monthly (annual / (cycle months + 1), as in Recocrop), a rain deficit can be made up by the farmer's water supply, soil pH if known. The best sowing months are the starts with the best score inside the chosen season. It is a **simplified re-implementation, not the official Recocrop code**.
4. The two scores are merged into a sorting score (`src/combine.py`): `(0.5 x ML + 0.5 x FAO)`, halved if FAO says the crop is almost impossible. It is **not a probability** and is never shown. Because the ML probabilities are near 0 or 1, the FAO score mainly decides the order of the 2nd/3rd crops and can demote a crop FAO rules out.
5. Season, water and land adjustments from the detailed ranking layer are applied to the best five, and the top three are shown.
Weights/thresholds are configurable domain assumptions, not scientific constants.

## Data sources and APIs
No source can be shown to be "the best"; these were chosen because they are free, documented, widely used and need no secret key for the simple screen.
| Source | Used for | Key needed | Limits |
|---|---|---|---|
| **NASA POWER** climatology (T2M, RH2M, PRECTOTCORR; AG community; 2001-2020 monthly means) | typical season weather + monthly climate for sowing months (simple screen) | no | ~50 km grid, reanalysis not station data |
| **FAO EcoCrop** (via the Recocrop R package) | crop requirement ranges: suitability engine, sowing months, FAO checks | n/a (data file) | expert opinion, one entry per crop; GPL package - check reuse terms |
| **Crop Recommendation dataset** | trains the ML models | n/a | derived/augmented table, undocumented N/P/K units |
| **Open-Meteo** | place-name search, rainfall history, current weather (fallbacks) | no | geocoder weak for small villages |
| **ISRIC SoilGrids** | optional pH (detailed screen) | no | modelled, slow, no P/K |
| **OpenWeatherMap** | optional current weather (detailed screen) | yes (optional) | instantaneous reading |
**Not live-tested:** the build sandbox cannot reach these services, so their parsing is tested with fake responses written from their documentation. NASA POWER's format (`properties.parameter.<PARAM>.<JAN..DEC>`, `-999` = missing) is the part most worth checking on your machine; if it differs, the app shows the type-it-yourself weather box instead of failing. Please run a real lookup once and tell me if anything does not match.

## Dataset and soil accuracy - what was checked, and what was not
You asked whether the crop and soil data are accurate. The honest picture:

* **What the dataset is.** The Crop Recommendation dataset is a derived table (as I understand its Kaggle description, it was built by augmenting rainfall, climate and fertilizer data for India - I could not verify this from the build sandbox), not a set of measured field trials. Its N, P, K units are undocumented, and its crop clusters are very cleanly separated, which is why test scores are so high. High test scores therefore say little about real-farm accuracy.
* **Soil from SoilGrids** is a modelled global map (about 250 m); it is useful for a first pH estimate, but a lab test or Soil Health Card value typed in by the farmer is better and always overrides it. SoilGrids gives no P or K.
* **Independent cross-check (new).** I compared the dataset with the **FAO EcoCrop** published requirement ranges for the same 22 crops (`tools/build_ecocrop_ranges.py`, `tools/dataset_vs_ecocrop.py`; results in `reports/metrics/dataset_vs_fao_ecocrop.*`). Share of dataset rows inside FAO's *possible* range, averaged over crops: **temperature 99%, pH 96%, annual rainfall 93%**; inside the narrower *optimal* range: temperature 82%, pH 66%, rainfall 62%. So the dataset is broadly consistent with FAO's survivable ranges but often not with its optimal ranges.
* **Rainfall unit - now evidence-backed.** Read as annual mm, **0%** of the dataset's rainfall values fit FAO's ranges; read as monthly mm x 12, **93%** do. That supports this project's monthly-scale rainfall convention (it was an inference before).
* **Crops where the dataset disagrees most with FAO** (share of the crop's rows inside FAO's possible range, only values below 90% shown):
  * **mothbeans** - pH 44% of its rows inside FAO's possible range
  * **mungbean** - annual rainfall 80% of its rows inside FAO's possible range
  * **blackgram** - pH 80% of its rows inside FAO's possible range
  * **pomegranate** - pH 85% of its rows inside FAO's possible range
  * **grapes** - temperature 82% of its rows inside FAO's possible range
  * **muskmelon** - annual rainfall 0% of its rows inside FAO's possible range
  * **orange** - temperature 87% of its rows inside FAO's possible range
  * **papaya** - annual rainfall 74% of its rows inside FAO's possible range
* **Limits of this check.** FAO EcoCrop values are *expert opinion*, one entry per crop was used (e.g. arabica for coffee, white jute, paddy rice), and a gap can come from either side - it does not prove the dataset wrong. The Recocrop package that redistributes the data is GPL (>= 3) and EcoCrop is FAO data: confirm reuse terms before publishing.
* **What the app does with it.** For the recommended crops and any crop you name it shows a *FAO reference check* (temperature, annual rainfall, pH inside/outside the published range). It is informational: it never changes the model's probabilities or the ranking.
* **What I did not do:** replace the dataset. I have no verified, more accurate field dataset available, and swapping in an unverified one would only look more accurate. To use a better one, see below.

### Using your own (more accurate) dataset
1. Make a CSV with the columns `N, P, K, temperature, humidity, ph, rainfall, label` (one row per observation; `label` = crop name in lowercase, e.g. `rice`). Keep rainfall in the same convention as the app (mean monthly mm, see "Weather integration") or change the convention consistently.
2. Train: `python -m src.train_models --data path/to/your.csv --provenance "Soil Health Card export, Tumakuru district, 2025"`. The script validates the schema, checks duplicates/near-duplicates, splits first, selects by training-CV, calibrates, and stores your provenance text in the metadata. All four input modes are retrained.
3. Crops must exist in the knowledge base. For a new crop add entries to `data/knowledge_base/crop_traits.json`, `organic_farming.json`, `ecocrop_ranges.json` and the translations (`data/i18n/`); the tests tell you what is missing.
4. Re-run `python tools/dataset_vs_ecocrop.py` (after pointing it at your CSV) to see how your data compares with the FAO ranges.

### Crops you name are always shown
Choose **"A crop I already have in mind"** (or tick preferred crops) in the sidebar. A section **"Crops you asked about"** then shows, for each crop: the model's rank among all 22 crops and its probability, the farmer-fit score, the FAO reference check, whether your weather is unusual compared with the training data for that crop (with the matching heavy-rain / drought / heat / humidity advice), and the crop is pre-selected in the SHAP and guidance sections, which can now be switched to **any** of the 22 crops. This works even when the model ranks the crop low (previously a crop outside the model's top 3 was never displayed).

## Input modes - it also works without soil data
Weather (temperature, humidity, rainfall) is the only required input. Soil values are optional, and the app automatically uses the **richest model the given inputs allow**. If SoilGrids does not respond or you have no soil test, you still get a recommendation from the location's weather.

Four models are trained with the identical leak-free procedure (same dataset, same stratified split, same training-CV selection rule, same calibration comparison); they differ only in which input columns they see:

| Inputs given | Model selected (training CV) | Test top-1 | Test top-3 | Calibration |
|---|---|---|---|---|
| Soil N, P, K, pH + weather | `naive_bayes` | 0.9932 | 1.0000 | isotonic |
| N, P, K + weather (no pH) | `random_forest` | 0.9886 | 1.0000 | isotonic |
| pH + weather (no N, P, K) | `random_forest` | 0.9659 | 1.0000 | sigmoid |
| Weather only (no soil values) | `naive_bayes` | 0.9045 | 1.0000 | isotonic |

*(calibrated model, 440-row held-out test split; generated by `python -m src.train_models`, files in `reports/metrics/variants_summary.json` and `reports/variants/<mode>/`)*

How to read this honestly:
* Fewer inputs means a less specific answer: weather alone is clearly weaker than weather + soil (top-1 falls from 0.993 to about 0.90). The app labels the mode it used and shows the accuracy of that mode.
* Top-3 is 1.000 for every mode on this test split because this dataset is clean and well separated. That is a property of the dataset, **not** a promise for real fields.
* Lone soil values are never fed to a model: N, P and K are used only together; a pH is used on its own; anything else given is reported as "not used".
* Calibration did not reliably help in the reduced modes: test log loss, uncalibrated vs the chosen calibration (lower is better):

| Mode | Uncalibrated | Calibrated (chosen by training CV) |
|---|---|---|
| Soil N, P, K, pH + weather | 0.0156 | 0.0152 |
| N, P, K + weather (no pH) | 0.0487 | 0.1004 |
| pH + weather (no N, P, K) | 0.1415 | 0.1527 |
| Weather only (no soil values) | 0.2276 | 0.4492 |

  The rule from the specification (calibrate; choose sigmoid vs isotonic by training-CV log loss) was applied unchanged, so the displayed probabilities are the calibrated ones even where the uncalibrated ones scored better. Treat probabilities in reduced modes as rough.
* SHAP explanations use the model of the mode that was used (so a weather-only result is explained by temperature, humidity and rainfall only).

## 1. Problem statement
Farmers choose crops using experience, but soil nutrients, pH and local climate interact in ways that are hard to judge by eye.
This project combines a machine-learning suitability model with the farmer's own constraints (water, season, land,
preferences) and with organic-farming knowledge, in one simple tool.

## 2. Objectives
1. Recommend the **Top-3** crops from N, P, K, soil pH, temperature, humidity and rainfall.
2. Accept location three ways (GPS, latitude/longitude, place name) and fetch weather/soil automatically where possible, with manual override everywhere.
3. Compare several ML models fairly (no data leakage) and select the model from training-set cross-validation only.
4. Provide calibrated probabilities, farmer-specific ranking, SHAP explanations.
5. Provide organic-farming guidance, organic-fertilizer how-to, and an organic-vs-conventional comparison.

**Contribution (stated modestly):** the integration of flexible location input, weather, automatic/manual soil input, leak-free model
comparison, Top-3 recommendation, a separate farmer-specific ranking layer, SHAP explanations and an organic-farming module in one
Python application. No claim is made that it is the first, best, or more accurate than other systems.

## 3. Features
Location (3 methods) · weather (OpenWeatherMap temperature/humidity + Open-Meteo rainfall climatology) · soil (SoilGrids pH + manual N/P/K/pH) ·
Top-3 ML prediction · farmer-specific ranking · SHAP explanation · organic guidance per crop · organic fertilizer module · organic vs conventional comparison ·
input validation and clear error messages throughout. **Excluded on purpose:** disease detection, price prediction, schemes, loans, forums, chatbot, authentication, yield prediction.

## 4. System architecture
```
FARMER
  |-- Location: GPS | lat/long | place name --> (geocoding) --> latitude, longitude
  |       |--> OpenWeatherMap (current temperature, humidity)  \
  |       |--> Open-Meteo history (monthly rainfall climatology) > manual override always possible
  |       |--> SoilGrids (pH; N shown as context only)         /
  |-- Soil: manual N, P, K, pH
  |-- Farm: land area, water availability, season, preferences
          v
  validation  -->  CORE ML (7 features only)  -->  calibrated Top-3 probabilities
                                                        v
                               FARMER-SPECIFIC RANKING (separate, configurable score)
                                                        v
                         SHAP explanation  +  organic guidance  +  fertilizer guidance
```
The core models use **only** subsets of `N, P, K, temperature, humidity, ph, rainfall` (the full model uses all seven; the reduced modes drop the soil columns that were not provided). Land area, water, season, preferences and location are
**not** ML features; they are used only in `src/ranking.py`.

Why Streamlit and not FastAPI + React: the reference repository's FastAPI/React stack mainly served authentication, a database,
multi-language UI, a chatbot and features excluded here. For a single-user decision-support demo it would add complexity without benefit.

## 5. Dataset
Crop Recommendation dataset (fields N, P, K, temperature, humidity, ph, rainfall, label). **Development dataset: repository-provided copy of the
Crop Recommendation dataset** (SHA-256 `54a5a6e5408668e6...`). It has not been verified to be identical to the official Kaggle release
(<https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset>); replace `data/crop_recommendation.csv` with the official file and re-train if needed.
Measured properties: 2200 rows, 22 crops, 100 rows per crop, no missing values, no exact duplicates, no near-duplicates (0.05-std rule).

**Unit handling.** The dataset's N/P/K units are not established by the source available during development (the reference repositories disagree: ppm vs kg/ha).
The app therefore shows N/P/K without units and attempts no conversions; soil-test values may not be directly comparable.

## 6. ML algorithms compared
Random Forest, XGBoost, Decision Tree, SVM (RBF, inside a scaling pipeline), Gaussian Naive Bayes. LightGBM and CatBoost are optional (`--include-optional`).
Hyper-parameters are common defaults and were **not tuned**. No model was declared best beforehand.

## 7. Data-leakage prevention
Both reference repositories add noisy copies of rows *before* the train/test split. On the reference repository's saved split I measured
29.4% of test rows having a training row within 0.1 std; in this project's split the same check (0.1 std) gives 0.0%.
Order of operations here:
```
raw data -> schema/value validation -> duplicate + near-duplicate inspection
 -> STRATIFIED 80/20 split (random_state=42) -> scaling/label-encoding fitted on training data only (inside Pipelines)
 -> 5-fold stratified CV on the training split -> model selection -> calibration comparison (training CV)
 -> ONE evaluation on the untouched test split
```
Augmentation is **off** (classes are balanced). `tests/` verify: no shared rows/indices between train and test, the saved split equals a recomputed split,
and that the near-duplicate detector would catch the leaky pattern.

## 8. Evaluation methodology
* **Selection rule (fixed before running):** highest mean CV macro-F1 on the training split; ties → higher CV Top-3, then lower CV log loss.
* **Top-3 accuracy** = share of samples whose true crop is among the model's three highest-probability classes.
* Precision / recall / F1 are macro-averaged over the 22 crops. Test metrics are shown for every model for transparency, but were not used to choose.

### Results (generated by `python -m src.train_models`; see `reports/metrics/`)
Dataset copy above, 1760 training rows / 440 test rows, trained 2026-10-02T20:36:57+00:00 UTC, scikit-learn 1.8.0.

| Model                  | CV Accuracy     | CV Macro-F1     |   CV Top-3 |   CV Log loss |   Test Accuracy |   Test Precision |   Test Recall |   Test F1 |   Test Top-3 |
|:-----------------------|:----------------|:----------------|-----------:|--------------:|----------------:|-----------------:|--------------:|----------:|-------------:|
| random_forest          | 0.9938 ± 0.0055 | 0.9937 ± 0.0056 |     1      |        0.0601 |          0.9932 |           0.9935 |        0.9932 |    0.9932 |       1      |
| xgboost                | 0.9920 ± 0.0028 | 0.9920 ± 0.0028 |     0.9994 |        0.0418 |          0.9864 |           0.9874 |        0.9864 |    0.9862 |       1      |
| decision_tree          | 0.9852 ± 0.0068 | 0.9852 ± 0.0068 |     0.9852 |        0.5325 |          0.9795 |           0.9806 |        0.9795 |    0.9794 |       0.9795 |
| svm                    | 0.9818 ± 0.0053 | 0.9817 ± 0.0053 |     1      |        0.1888 |          0.9886 |           0.9894 |        0.9886 |    0.9886 |       1      |
| naive_bayes (selected) | 0.9949 ± 0.0042 | 0.9949 ± 0.0042 |     1      |        0.0158 |          0.9955 |           0.9959 |        0.9955 |    0.9954 |       1      |

Selected by the rule: **naive_bayes**. How to read this honestly:
* The top models are separated by **less than one fold-to-fold standard deviation** (e.g. Naive Bayes CV macro-F1 0.9949 ± 0.0042 vs Random Forest 0.9937 ± 0.0056). Treat them as comparable; the selection is rule-based, not a proof that one algorithm is superior.
* The test set has only 440 rows, so one sample is ≈0.23 percentage points.
* The dataset's classes are very cleanly separable, so high scores here do not imply equally high performance on real farms.
* `--model-override <name>` lets you pick another model manually; this is recorded in the metadata as a manual override.

Confusion matrices: `reports/confusion_matrices/`.

## 9. Probability calibration
The selected model is wrapped in `CalibratedClassifierCV` (3 inner folds). **Sigmoid** and **isotonic** were compared with 5-fold CV on the training split and the lower log loss was chosen (isotonic).

| Training-CV (out-of-fold) | Log loss | Brier | ECE (10 bins) |
|---|---|---|---|
| uncalibrated | 0.0158 | 0.0093 | 0.0030 |
| sigmoid | 0.0693 | 0.0118 | 0.0483 |
| isotonic | 0.0339 | 0.0094 | 0.0023 |

Test split (selected model):

| Version | Accuracy | Top-3 | Log loss | Brier | ECE |
|---|---|---|---|---|---|
| uncalibrated | 0.9955 | 1.0000 | 0.0156 | 0.0096 | 0.0064 |
| isotonic | 0.9932 | 1.0000 | 0.0152 | 0.0098 | 0.0035 |

Reliability diagram: `reports/calibration/reliability_test.png`. **Honest reading:** for this model the *uncalibrated* probabilities were already at least as good as either
calibrated version in training-CV log loss, so calibration did not demonstrably help; the spec-required calibration step was kept and reported as is.
Two practical consequences, both handled and documented:
1. Isotonic calibration produces exact zeros in the tail (168/440 test rows have probability 0 at rank 3). Probabilities are compared at the 0.1% display resolution and exact ties are ordered by the uncalibrated model (`rank_classes`). Probabilities themselves are never altered.
2. The model is very peaked: the top class has probability > 0.99 for 96.8% of test rows, so ranks 2-3 are usually "<0.1%". That reflects how separable the dataset is, not real-world certainty. If you want more informative ranks 2-3, train with `--model-override random_forest` and compare.

No fixed confidence cut-off (e.g. 85%) and no "No suitable crop" label are used.

## 10. Weather integration
* `OPENWEATHER_API_KEY` from the environment (`.env`) or pasted into the sidebar box (kept only in the browser session), never in code. **If there is no key, or OpenWeatherMap fails, the app automatically uses Open-Meteo's free current-weather API** (a real reading, labelled as such) and says which source was used. If every source fails you get a readable message and can type the values. Keys are never included in error messages.
* **Temperature & humidity** come from OpenWeatherMap's *current* weather: an instantaneous reading, not a seasonal average - the UI says so; override freely.
* **Rainfall convention (documented assumption):** the dataset's rainfall definition is undocumented (values 20-299 mm, consistent in magnitude with monthly-scale totals - an inference, not a fact). This project defines rainfall as the **mean monthly precipitation total (mm/month)** averaged over the selected window (season months or whole year) and the last 5 complete years, from the Open-Meteo Historical Weather API. Current/hourly rain is never used. Seasons are simplified non-overlapping windows (Kharif Jun-Oct, Rabi Nov-Feb, Zaid Mar-May) set in `src/config.py`.
* No random or synthetic fallback exists (tested).

## 11. Location integration
`src/location_service.py`: (A) browser GPS via `streamlit-geolocation`, (B) manual latitude/longitude, (C) place name → Open-Meteo Geocoding API (no key; "Village, District, State" re-ranks matches by district/state; India-restricted by default, optional). All paths yield validated coordinates; invalid input, `0,0`, denied GPS, geocoder failures and "not found" raise readable errors - never a silent default. Locations outside an approximate India bounding box get a notice but are not blocked. Village-level coverage of the geocoder is limited; use coordinates if a place is not found.

## 12. Soil integration
SoilGrids 2.0 (ISRIC) provides modelled **pH** (0-30 cm, thickness-weighted from the layers' own `d_factor`) which pre-fills the pH field (farmer can override) and **total nitrogen (g/kg) for context only** - it is *not* used as the model's N and no conversion is claimed. SoilGrids provides no P or K: enter N, P, K manually. SoilGrids is a slow, rate-limited free service, so the lookup is deliberately light and forgiving: pH is requested first and on its own (the optional nitrogen *context* request can fail without affecting it), requests wait up to 45 s and are retried once on timeout/network/5xx/429 errors, results are remembered per location during the session, and "Fetch everything" waits only ~20 s for soil. Soil input defaults to **manual**; choose "Automatic pH" to try SoilGrids. A SoilGrids failure shows a yellow warning and never blocks typing the values. If it is still unavailable (or has no data for the point) a message appears and manual entry continues - this never blocks the recommendation.

## 13. Farmer-specific ranking
`ML Top-3 → src/ranking.py → final order`. Score = weighted average of five components in [0,1]: ML probability, water match, season match, preference match, land suitability.
Weights and all scoring tables are in `config/ranking_weights.yaml`; crop descriptors (season, water need, perennial) are in `data/knowledge_base/crop_traits.json`.
**These are configurable domain assumptions - not scientifically optimal or universal values and not verified against an agronomic source.** The result is a "farmer-fit score", not a probability; the ML probability is carried through unchanged.
Defaults: ML 0.50, water 0.20, season 0.15, preference 0.10, land 0.05 (rationale in the YAML).

## 14. SHAP explainability
**SHAP = SHapley Additive exPlanations.** For one prediction it splits the model's output for a crop into additive contributions of each input feature; positive pushes towards the crop, negative pushes away.
Implementation: `shap.TreeExplainer` for tree models, `shap.KernelExplainer` otherwise (as for the selected naive_bayes model). The explainer explains the **uncalibrated base classifier** of the selected algorithm (fitted on the training split); calibrated and base top-1 agree on 99.8% of test rows. A test checks SHAP additivity (baseline + Σ SHAP = model output). Strength words in the plain-language text (strong ≥30% / moderate ≥10% / slight of total |SHAP|) are a presentation choice. Global report on test rows: `reports/shap/` - mean |SHAP| overall: K (0.044), humidity (0.038), rainfall (0.033), P (0.023), N (0.020), temperature (0.012), ph (0.007).
SHAP describes the model's behaviour, not agronomic causation.

## 15. Organic farming module
`data/knowledge_base/organic_farming.json` (22 crops), `organic_methods.json` (practices, nutrient/pH context, comparison), `src/organic_guidance.py`.
Qualitative only: soil preparation, nutrient management, rotation/intercropping, water, weeds, pest & disease (IPM), pH management. **For every one of the 22 crops** it also lists (a) *organic* fertilizer options and (b) *normal (conventional)* fertilizers side by side (names and roles only), and (c) crop-specific advice for **heavy rainfall, low rainfall/drought, high temperature and high humidity**. The app additionally compares your rainfall/temperature/humidity with the middle 50% of the training rows for that crop and shows the matching advice when your value is outside that range. The only data-driven element is a comparison of your N/P/K with the training-split quartiles for the recommended crop ("below / within / above typical") - no absolute low/high claims because units are undocumented.
**Status: written from general agronomic knowledge, not reviewed by an agronomist; sources listed are general reference organisations (FAO, NCONF, ICAR/KVK, NPOP, IFOAM), not page-level citations. Have it reviewed before real-world use.** The two reference repositories' fertilizer formulas were *not* used.

## 16. Organic fertilizer module
`organic_fertilizers.json`: compost, vermicompost, green manure, bio-fertilizers, organic soil amendments - each with materials, preparation, general use, precautions, advantages, limitations. **No quantities, ratios or dosages are given for organic or conventional fertilizers** (a test scans the knowledge base for application-rate patterns); they depend on soil tests, crop and product labels. An educational organic-vs-conventional table (nutrients, soil, pests, chemical inputs, sustainability, labour, limitations) makes no claim that either is universally better.

## Using the app (quick guide)
*Simple screen (default):* answer the three questions (or tap the microphone and say them) and press **Show me the best crops**. The steps below describe the **Detailed** screen.
0. Choose your language (English / ಕನ್ನಡ / हिन्दी) at the top of the sidebar.
1. Pick a location method in the sidebar and set the location.
2. Click **⚡ Fetch weather, rainfall and soil pH** (or type the values manually).
3. Enter N, P, K (and pH if SoilGrids did not fill it). A checklist shows what is still missing.
4. Click **Get crop recommendation** and scroll through sections 5-10.

**Troubleshooting:** *"API key not configured"* - not an error any more: Open-Meteo is used automatically; add a key in the sidebar only if you specifically want OpenWeatherMap. *SoilGrids timed out* - it is often slow; type N, P, K and pH manually. *Recommendation button greyed out* - the blue box above it lists the missing inputs.

## 17. Installation
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # Python 3.10+ (developed on 3.12)
```
## 18. Environment variables
```bash
cp .env.example .env        # then edit .env
OPENWEATHER_API_KEY=your_key_here
```
Without a key the app still works: enter temperature and humidity manually. Open-Meteo and SoilGrids need no key.
## 19. How to train
```bash
python -m src.train_models                    # ~2 min on 1 CPU (trains the 4 input modes); writes models/, reports/
python -m src.train_models --include-optional # also LightGBM / CatBoost (pip install them first)
python -m src.train_models --model-override random_forest   # manual choice (recorded as such)
```
**scikit-learn version:** the saved models were trained with scikit-learn 1.8.0. A different version prints an `InconsistentVersionWarning` and usually still works; to be safe, retrain once with the command above on your machine.
Outputs: `models/trained_models/crop_model.joblib` + `model_metadata.json`, `reports/metrics|confusion_matrices|calibration|shap`. Files: `crop_model*.joblib` / `model_metadata*.json` (one pair per input mode). Model binaries are git-ignored because they are reproducible.
## 20. How to run
The browser opens by itself - there is no link to copy. Use whichever is easiest:
* **VS Code:** open the project folder, open `app.py`, click the **▶ Run Python File** button (or press **F5** and choose "Run Crop App").
* **Windows:** double-click `run.bat`.   **Mac/Linux:** `./run.sh`
* **Terminal:** `python app.py`  (or `streamlit run app.py`)

If the browser does not open (for example on a remote server), open <http://localhost:8501> manually. GPS needs the page on `localhost` or HTTPS and browser permission.
## Testing
```bash
python -m pytest -q       # 559 tests, no network needed (HTTP is faked); includes the full app flow in all three languages, voice and terrace farming
```
## 21. Project structure
```
app.py  requirements.txt  .env.example  .gitignore
config/ranking_weights.yaml
data/crop_recommendation.csv   data/i18n/{ui,kb}_{en,kn,hi}.json, glossary.json, data/knowledge_base/terrace_garden*.json, config/garden_weights.yaml   .streamlit/config.toml   data/knowledge_base/{crop_traits,organic_farming,organic_fertilizers,organic_methods}.json
models/trained_models/   reports/{metrics,confusion_matrices,calibration,shap}/
src/ config, i18n, http_utils, data_preprocessing, train_models, evaluate_models, calibration, prediction,
     explainability, ranking, location_service, weather_service, soil_service, organic_guidance
tests/ test_terrace, test_terrace_screen, test_garden, test_glossary, test_voice_intents, test_voice_speech_and_js, test_voice_app, js/voice_component.test.js, test_i18n, test_preprocessing, test_prediction, test_ranking, test_location, test_weather, test_soil, test_organic, test_app_smoke
notebooks/experimentation.ipynb
```
## 22. Limitations
* **External APIs were not exercised live during development** (the build sandbox blocked them with HTTP 403). Their parsing and every failure path are covered by tests using faked responses written from the providers' documented formats; please run each once with real network access (and an OpenWeatherMap key) and report any mismatch.
* The dataset is tabular, balanced and highly separable; the rainfall and N/P/K definitions are undocumented; dataset provenance is unverified.
* Rainfall convention (supported by the FAO cross-check, but still a convention), season windows, crop traits and ranking weights are assumptions. The FAO ranges are expert opinion.
* OpenWeatherMap values are instantaneous; SoilGrids is a coarse (≈250 m) modelled product; P and K are not available automatically.
* Models are untuned; model differences are within CV noise; the test set is small.
* Calibration did not measurably help the selected model; ranks 2-3 are often near zero. The weather-only mode is clearly less accurate than the full model.
* Organic content is qualitative, unreviewed by an expert, and contains no rates.
* The model ignores crop varieties, pests, markets, field history and economics.
## 23. Future improvements
Verify/replace the dataset with the official copy and documented units; nested hyper-parameter tuning; repeated CV with significance tests; Open-Meteo seasonal climatology for temperature/humidity too; district-level soil-test integration; expert review of the knowledge base and traits; regional crop calendars; multilingual UI.
## 24. References
* Dataset: Ingle, A., *Crop Recommendation Dataset* (Kaggle).
* Poggio, L. et al. (2021). SoilGrids 2.0. *SOIL* 7, 217-240. ISRIC - World Soil Information.
* Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
* Niculescu-Mizil, A. & Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML*.
* Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12.
* Chen, T. & Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD*. · Breiman, L. (2001). Random forests. *Machine Learning* 45.
* Open-Meteo (open-meteo.com) weather, historical and geocoding APIs; OpenWeatherMap current-weather API.
* General organic-farming references: FAO Organic Agriculture; NCONF (Govt. of India); ICAR/KVK; NPOP (APEDA); IFOAM - Organics International.
* Conceptual inspiration only (no code copied): github.com/arbaaz-01/Crop-Recommendation-Model and github.com/7H-ANKUR/CROP-ADVISORY-SIH25010.
