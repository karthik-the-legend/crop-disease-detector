import type { ActionId, L5 } from './actions'

export type Severity = 'critical' | 'moderate' | 'mild' | 'healthy'
export type Kind = 'fungus' | 'bacteria' | 'virus' | 'pest' | 'disorder' | 'healthy'

export interface Condition {
  name: L5
  sign: L5
  kind: Kind
  severity: Severity
  now: ActionId[]
  later: ActionId[]
}

export const CROPS: Record<string, L5> = {
  Rice: ['Rice', 'धान', 'వరి', 'நெல்', 'ಭತ್ತ'],
  Cotton: ['Cotton', 'कपास', 'పత్తి', 'பருத்தி', 'ಹತ್ತಿ'],
  Tomato: ['Tomato', 'टमाटर', 'టమాటా', 'தக்காளி', 'ಟೊಮೆಟೊ'],
  Potato: ['Potato', 'आलू', 'బంగాళాదుంప', 'உருளைக்\u00adகிழங்கு', 'ಆಲೂಗಡ್ಡೆ'],
  'Corn_(maize)': ['Maize', 'मक्का', 'మొక్కజొన్న', 'மக்காச்\u00adசோளம்', 'ಮೆಕ್ಕೆಜೋಳ'],
  'Pepper,_bell': ['Capsicum', 'शिमला मिर्च', 'క్యాప్సికం', 'குடை\u00adமிளகாய்', 'ದೊಣ್ಣೆ ಮೆಣಸು'],
  Grape: ['Grape', 'अंगूर', 'ద్రాక్ష', 'திராட்சை', 'ದ್ರಾಕ್ಷಿ'],
  Orange: ['Orange', 'संतरा', 'నారింజ', 'ஆரஞ்சு', 'ಕಿತ್ತಳೆ'],
  Apple: ['Apple', 'सेब', 'ఆపిల్', 'ஆப்பிள்', 'ಸೇಬು'],
  Soybean: ['Soybean', 'सोयाबीन', 'సోయాబీన్', 'சோயா', 'ಸೋಯಾಬೀನ್'],
  Squash: ['Squash', 'कद्दू', 'గుమ్మడి', 'பூசணி', 'ಕುಂಬಳ'],
  Strawberry: ['Strawberry', 'स्ट्रॉबेरी', 'స్ట్రాబెర్రీ', 'ஸ்ட்ராபெரி', 'ಸ್ಟ್ರಾಬೆರಿ'],
  Peach: ['Peach', 'आड़ू', 'పీచ్', 'பீச்', 'ಪೀಚ್'],
  'Cherry_(including_sour)': ['Cherry', 'चेरी', 'చెర్రీ', 'செர்ரி', 'ಚೆರ್ರಿ'],
  Blueberry: ['Blueberry', 'ब्लूबेरी', 'బ్లూబెర్రీ', 'புளுபெரி', 'ಬ್ಲೂಬೆರಿ'],
  Raspberry: ['Raspberry', 'रास्पबेरी', 'రాస్ప్బెర్రీ', 'ராஸ்பெரி', 'ರಾಸ್ಪ್ಬೆರಿ'],
}

const c = (name: L5, sign: L5, kind: Kind, severity: Severity, now: ActionId[], later: ActionId[]): Condition =>
  ({ name, sign, kind, severity, now, later })

const NONE: L5 = ['Healthy', 'स्वस्थ', 'ఆరోగ్యంగా ఉంది', 'ஆரோக்கியம்', 'ಆರೋಗ್ಯಕರ']
const NONE_SIGN: L5 = ['Even green colour, no spots, no curling.', 'एक समान हरा रंग, न धब्बे, न मुड़ी पत्ती।',
  'సమానమైన ఆకుపచ్చ రంగు, మచ్చలు లేవు, ముడత లేదు.', 'சீரான பச்சை நிறம், புள்ளியோ சுருளோ இல்லை.',
  'ಸಮನಾದ ಹಸಿರು ಬಣ್ಣ, ಚುಕ್ಕೆ ಇಲ್ಲ, ಮುದುಡಿಲ್ಲ.']
const healthy = c(NONE, NONE_SIGN, 'healthy', 'healthy', ['keepUp'], ['weekly'])

const EARLY: L5 = ['Early blight', 'अगेती झुलसा', 'ఆకుమచ్చ తెగులు (ఎర్లీ బ్లైట్)', 'முன் இலைக்கருகல்', 'ಮುಂಚಿನ ಅಂಗಮಾರಿ']
const LATE: L5 = ['Late blight', 'पछेती झुलसा', 'లేట్ బ్లైట్ తెగులు', 'பின் இலைக்கருகல்', 'ತಡವಾದ ಅಂಗಮಾರಿ']
const EARLY_S: L5 = ['Brown spots with rings like a target, on the older, lower leaves first.',
  'पहले नीचे की पुरानी पत्तियों पर निशाने जैसे छल्लों वाले भूरे धब्बे।',
  'ముందుగా కింది ముదురు ఆకులపై వలయాలున్న గోధుమ మచ్చలు.',
  'முதலில் கீழ் முதிர் இலைகளில் வளையங்களுடன் பழுப்புப் புள்ளிகள்.',
  'ಮೊದಲು ಕೆಳಗಿನ ಹಳೆಯ ಎಲೆಗಳಲ್ಲಿ ಉಂಗುರಗಳಿರುವ ಕಂದು ಚುಕ್ಕೆ.']
const LATE_S: L5 = ['Large dark, wet-looking patches. White fuzz under the leaf in damp weather.',
  'बड़े गहरे, गीले दिखने वाले धब्बे। नमी में पत्ती के नीचे सफ़ेद फफूंद।',
  'పెద్ద ముదురు, తడిగా కనిపించే మచ్చలు. తేమలో ఆకు కింద తెల్లని బూజు.',
  'பெரிய கருமையான ஈரத் திட்டுகள். ஈர வானிலையில் இலையடியில் வெண் பூஞ்சை.',
  'ದೊಡ್ಡ ಕಪ್ಪು, ಒದ್ದೆಯಂತೆ ಕಾಣುವ ಮಚ್ಚೆ. ತೇವದಲ್ಲಿ ಎಲೆ ಕೆಳಗೆ ಬಿಳಿ ಬೂಷ್ಟು.']
const BSPOT: L5 = ['Bacterial spot', 'जीवाणु धब्बा', 'బాక్టీరియా మచ్చ తెగులు', 'பாக்டீரியா புள்ளி நோய்', 'ಬ್ಯಾಕ್ಟೀರಿಯಾ ಚುಕ್ಕೆ ರೋಗ']
const BSPOT_S: L5 = ['Small dark spots, often with a yellow edge. The middle may dry and fall out.',
  'छोटे गहरे धब्बे, अक्सर पीले किनारे वाले। बीच का भाग सूखकर गिर सकता है।',
  'చిన్న ముదురు మచ్చలు, తరచుగా పసుపు అంచుతో. మధ్య భాగం ఎండి రాలవచ్చు.',
  'சிறிய கரும் புள்ளிகள், பெரும்பாலும் மஞ்சள் விளிம்புடன். நடுப்பகுதி உதிரலாம்.',
  'ಸಣ್ಣ ಕಪ್ಪು ಚುಕ್ಕೆ, ಹೆಚ್ಚಾಗಿ ಹಳದಿ ಅಂಚು. ಮಧ್ಯಭಾಗ ಒಣಗಿ ಉದುರಬಹುದು.']
const MILDEW: L5 = ['Powdery mildew', 'चूर्णिल आसिता', 'బూడిద తెగులు', 'சாம்பல் நோய்', 'ಬೂದಿ ರೋಗ']
const MILDEW_S: L5 = ['White powder on the leaf that rubs off on your finger.', 'पत्ती पर सफ़ेद पाउडर, जो उँगली पर लग जाता है।',
  'ఆకుపై తెల్లని పొడి, వేలితో రుద్దితే అంటుకుంటుంది.', 'இலை மேல் வெள்ளைப் பொடி; விரலில் ஒட்டும்.',
  'ಎಲೆ ಮೇಲೆ ಬಿಳಿ ಪುಡಿ, ಬೆರಳಿಗೆ ಅಂಟುತ್ತದೆ.']
const BROT: L5 = ['Black rot', 'काला सड़न', 'నల్ల కుళ్లు తెగులు', 'கருப்பு அழுகல்', 'ಕಪ್ಪು ಕೊಳೆ ರೋಗ']

export const CONDITIONS: Record<string, Condition> = {
  Rice___Bacterial_leaf_blight: c(
    ['Bacterial leaf blight', 'जीवाणु झुलसा', 'బాక్టీరియా ఎండాకు తెగులు', 'பாக்டீரியா இலைக்கருகல்', 'ದುಂಡಾಣು ಎಲೆ ಅಂಗಮಾರಿ'],
    ['Pale yellow, wavy stripes drying from the leaf tip and edges downwards.', 'पत्ती की नोक और किनारों से नीचे की ओर सूखती पीली, लहरदार धारियाँ।',
      'ఆకు కొన, అంచుల నుంచి కిందికి ఎండే పసుపు అలల చారలు.', 'இலை நுனி, ஓரத்திலிருந்து கீழ்நோக்கிக் காயும் மஞ்சள் அலைக் கோடுகள்.', 'ಎಲೆ ತುದಿ ಮತ್ತು ಅಂಚಿನಿಂದ ಕೆಳಗೆ ಒಣಗುವ ಹಳದಿ ಅಲೆಯ ಪಟ್ಟಿ.'],
    'bacteria', 'critical', ['drain', 'lessN', 'dryWork', 'copper', 'scout'], ['resistant', 'cleanSeed', 'debris']),
  Rice___Blast: c(
    ['Rice blast', 'झोंका रोग', 'అగ్గి తెగులు', 'குலை நோய்', 'ಬೆಂಕಿ ರೋಗ'],
    ['Eye-shaped spots, pointed at both ends, with a grey middle and brown edge.', 'दोनों सिरों से नुकीले, आँख जैसे धब्बे; बीच में स्लेटी, किनारा भूरा।',
      'రెండు చివరలా మొనదేలిన కంటి ఆకారపు మచ్చలు; మధ్యలో బూడిద, అంచు గోధుమ.', 'இரு முனையும் கூர்மையான கண் வடிவப் புள்ளிகள்; நடுவில் சாம்பல், விளிம்பு பழுப்பு.', 'ಎರಡೂ ತುದಿ ಚೂಪಾದ ಕಣ್ಣಿನ ಆಕಾರದ ಚುಕ್ಕೆ; ಮಧ್ಯ ಬೂದು, ಅಂಚು ಕಂದು.'],
    'fungus', 'critical', ['fungicideNow', 'lessN', 'keepWet', 'scout'], ['resistant', 'cleanSeed', 'debris']),
  Rice___Brown_spot: c(
    ['Brown spot', 'भूरा धब्बा', 'గోధుమ మచ్చ తెగులు', 'பழுப்புப் புள்ளி நோய்', 'ಕಂದು ಚುಕ್ಕೆ ರೋಗ'],
    ['Many small, round or oval brown spots spread over the leaf.', 'पूरी पत्ती पर कई छोटे, गोल या अंडाकार भूरे धब्बे।',
      'ఆకంతా చిన్న, గుండ్రని లేదా కోడిగుడ్డు ఆకారపు గోధుమ మచ్చలు.', 'இலை முழுதும் சிறிய வட்ட அல்லது நீள்வட்டப் பழுப்புப் புள்ளிகள்.', 'ಎಲೆ ತುಂಬ ಸಣ್ಣ, ದುಂಡು ಅಥವಾ ಅಂಡಾಕಾರದ ಕಂದು ಚುಕ್ಕೆ.'],
    'fungus', 'moderate', ['soilTest', 'evenWater', 'fungicide', 'scout'], ['cleanSeed', 'debris', 'resistant']),
  Rice___Tungro: c(
    ['Tungro', 'टुंग्रो', 'టుంగ్రో వైరస్', 'துங்ரோ', 'ಟುಂಗ್ರೋ'],
    ['Yellow to orange leaves from the tip, on short plants with few tillers.', 'नोक से पीली-नारंगी पत्तियाँ, पौधे छोटे और कल्ले कम।',
      'కొన నుంచి పసుపు-నారింజ ఆకులు; మొక్కలు పొట్టిగా, పిలకలు తక్కువ.', 'நுனியிலிருந்து மஞ்சள்-ஆரஞ்சு இலைகள்; குட்டைச் செடி, குறைந்த தூர்கள்.', 'ತುದಿಯಿಂದ ಹಳದಿ-ಕಿತ್ತಳೆ ಎಲೆ; ಗಿಡ ಕುಳ್ಳ, ತೆಂಡೆ ಕಡಿಮೆ.'],
    'virus', 'critical', ['noCure', 'pullPlants', 'hopper', 'scout'], ['resistant', 'onTime', 'debris']),

  Cotton___Bacterial_blight: c(
    ['Bacterial blight', 'जीवाणु झुलसा', 'బాక్టీరియా నల్ల మచ్చ తెగులు', 'பாக்டீரியா கருகல்', 'ದುಂಡಾಣು ಅಂಗಮಾರಿ'],
    ['Dark, wet spots with straight sides, stopped by the leaf veins.', 'नसों से घिरे, सीधे किनारों वाले गहरे गीले धब्बे।',
      'ఈనెల మధ్య కోణాకారపు ముదురు తడి మచ్చలు.', 'நரம்புகளுக்கு இடையே கோண வடிவ கரும் ஈரப் புள்ளிகள்.', 'ನರಗಳ ನಡುವೆ ಕೋನಾಕಾರದ ಕಪ್ಪು ಒದ್ದೆ ಚುಕ್ಕೆ.'],
    'bacteria', 'critical', ['removeLeaves', 'copper', 'dryWork', 'scout'], ['cleanSeed', 'resistant', 'debris']),
  Cotton___Leaf_curl_virus: c(
    ['Leaf curl virus', 'पत्ती मरोड़ वायरस', 'ఆకు ముడత వైరస్', 'இலைச்சுருள் வைரஸ்', 'ಎಲೆ ಮುಟುರು ವೈರಸ್'],
    ['Leaves curl up or down with thick, dark veins. Plants stay short.', 'पत्तियाँ ऊपर या नीचे मुड़ती हैं, नसें मोटी और गहरी। पौधे छोटे रहते हैं।',
      'ఆకులు పైకి లేదా కిందికి ముడుచుకుంటాయి, ఈనెలు మందంగా ఉంటాయి. మొక్కలు పొట్టిగా ఉంటాయి.', 'இலைகள் மேலோ கீழோ சுருளும்; நரம்புகள் தடிக்கும். செடி குட்டையாகும்.', 'ಎಲೆ ಮೇಲೆ ಅಥವಾ ಕೆಳಗೆ ಮುದುಡುತ್ತದೆ, ನರ ದಪ್ಪ. ಗಿಡ ಕುಳ್ಳಗಿರುತ್ತದೆ.'],
    'virus', 'critical', ['noCure', 'whitefly', 'pullPlants', 'neem'], ['resistant', 'onTime', 'debris']),
  Cotton___Jassid_damage: c(
    ['Jassid (leafhopper) damage', 'फुदका (जैसिड) का नुकसान', 'పచ్చదోమ నష్టం', 'தத்துப்பூச்சி சேதம்', 'ಜಿಗಿಹುಳು ಹಾನಿ'],
    ['Leaf edges turn yellow, then red, and curl down.', 'पत्ती के किनारे पीले, फिर लाल होकर नीचे मुड़ते हैं।',
      'ఆకు అంచులు పసుపు, తర్వాత ఎరుపుగా మారి కిందికి ముడుచుకుంటాయి.', 'இலை விளிம்பு மஞ்சளாகி, சிவந்து, கீழ்நோக்கிச் சுருளும்.', 'ಎಲೆ ಅಂಚು ಹಳದಿ, ನಂತರ ಕೆಂಪಾಗಿ ಕೆಳಗೆ ಮುದುಡುತ್ತದೆ.'],
    'pest', 'moderate', ['neem', 'friends', 'lessN', 'scout'], ['resistant', 'onTime']),
  Cotton___Leaf_reddening: c(
    ['Leaf reddening', 'पत्ती लाल होना', 'ఆకు ఎర్రబారడం', 'இலை சிவத்தல்', 'ಎಲೆ ಕೆಂಪಾಗುವಿಕೆ'],
    ['Whole leaves turn red or purple, older leaves first, without curling.', 'पूरी पत्ती लाल या बैंगनी, पहले पुरानी पत्तियाँ, बिना मुड़े।',
      'ముదురు ఆకులు ముందుగా, ముడత లేకుండా పూర్తిగా ఎరుపు లేదా ఊదాగా మారతాయి.', 'முதிர் இலைகள் முதலில், சுருளாமல் முழுதும் சிவப்பு அல்லது ஊதாவாகும்.', 'ಹಳೆಯ ಎಲೆ ಮೊದಲು, ಮುದುಡದೆ ಪೂರ್ತಿ ಕೆಂಪು ಅಥವಾ ನೇರಳೆಯಾಗುತ್ತದೆ.'],
    'disorder', 'moderate', ['magnesium', 'evenWater', 'soilTest'], ['onTime']),
  Cotton___Herbicide_damage: c(
    ['Weedkiller damage', 'खरपतवारनाशक से नुकसान', 'కలుపు మందు నష్టం', 'களைக்கொல்லி சேதம்', 'ಕಳೆನಾಶಕ ಹಾನಿ'],
    ['Narrow, stretched or finger-like new leaves after spraying nearby.', 'पास में छिड़काव के बाद पतली, खिंची या उँगली जैसी नई पत्तियाँ।',
      'దగ్గరలో పిచికారీ తర్వాత సన్నని, సాగిన వేళ్లలాంటి కొత్త ఆకులు.', 'அருகில் தெளித்த பின் குறுகிய, விரல் போன்ற புது இலைகள்.', 'ಹತ್ತಿರ ಸಿಂಪಡಿಸಿದ ನಂತರ ಕಿರಿದಾದ, ಬೆರಳಿನಂತಹ ಹೊಸ ಎಲೆ.'],
    'disorder', 'moderate', ['sprayer', 'evenWater', 'scout'], []),
  Cotton___healthy: healthy,

  Tomato___Bacterial_spot: c(BSPOT, BSPOT_S, 'bacteria', 'critical', ['removeLeaves', 'copper', 'baseWater', 'dryWork'], ['cleanSeed', 'rotate', 'debris']),
  Tomato___Early_blight: c(EARLY, EARLY_S, 'fungus', 'moderate', ['removeLeaves', 'baseWater', 'airflow', 'fungicide'], ['rotate', 'debris', 'resistant']),
  Tomato___Late_blight: c(LATE, LATE_S, 'fungus', 'critical', ['fungicideNow', 'pullPlants', 'baseWater', 'scout'], ['resistant', 'cleanSeed', 'debris']),
  Tomato___Leaf_Mold: c(
    ['Leaf mould', 'पत्ती फफूंद', 'ఆకు బూజు తెగులు', 'இலைப் பூஞ்சை', 'ಎಲೆ ಬೂಷ್ಟು'],
    ['Pale yellow patches on top, olive or brown velvet underneath.', 'ऊपर हल्के पीले धब्बे, नीचे जैतूनी या भूरी मखमली फफूंद।',
      'పైన లేత పసుపు మచ్చలు, కింద ఆలివ్ లేదా గోధుమ మఖమల్ బూజు.', 'மேலே வெளிர் மஞ்சள் திட்டு, அடியில் பழுப்பு வெல்வெட் பூஞ்சை.', 'ಮೇಲೆ ತಿಳಿ ಹಳದಿ ಮಚ್ಚೆ, ಕೆಳಗೆ ಕಂದು ಮಖಮಲ್ ಬೂಷ್ಟು.'],
    'fungus', 'mild', ['airflow', 'baseWater', 'removeLeaves'], ['resistant', 'debris']),
  Tomato___Septoria_leaf_spot: c(
    ['Septoria leaf spot', 'सेप्टोरिया पत्ती धब्बा', 'సెప్టోరియా ఆకుమచ్చ', 'செப்டோரியா இலைப்புள்ளி', 'ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ'],
    ['Many small round spots with a grey middle and dark edge, on lower leaves.', 'नीचे की पत्तियों पर कई छोटे गोल धब्बे; बीच में स्लेटी, किनारा गहरा।',
      'కింది ఆకులపై చిన్న గుండ్రని మచ్చలు; మధ్యలో బూడిద, అంచు ముదురు.', 'கீழ் இலைகளில் சிறு வட்டப் புள்ளிகள்; நடுவில் சாம்பல், கரும் விளிம்பு.', 'ಕೆಳ ಎಲೆಗಳಲ್ಲಿ ಸಣ್ಣ ದುಂಡು ಚುಕ್ಕೆ; ಮಧ್ಯ ಬೂದು, ಅಂಚು ಕಪ್ಪು.'],
    'fungus', 'moderate', ['removeLeaves', 'baseWater', 'airflow', 'fungicide'], ['rotate', 'debris']),
  'Tomato___Spider_mites Two-spotted_spider_mite': c(
    ['Spider mites', 'लाल मकड़ी', 'ఎర్ర నల్లి', 'சிவப்புச் சிலந்தி', 'ಕೆಂಪು ನುಸಿ'],
    ['Tiny pale dots, bronzed leaves and fine webs underneath.', 'छोटे हल्के बिंदु, काँसे जैसी पत्ती और नीचे महीन जाला।',
      'చిన్న లేత చుక్కలు, కంచు రంగు ఆకులు, కింద సన్నని గూడు.', 'சிறு வெளிர் புள்ளிகள், வெண்கல நிற இலை, அடியில் மெல்லிய வலை.', 'ಸಣ್ಣ ತಿಳಿ ಚುಕ್ಕೆ, ಕಂಚಿನ ಬಣ್ಣದ ಎಲೆ, ಕೆಳಗೆ ತೆಳು ಬಲೆ.'],
    'pest', 'moderate', ['washMites', 'neem', 'friends', 'scout'], ['evenWater', 'debris']),
  Tomato___Target_Spot: c(
    ['Target spot', 'टारगेट धब्बा', 'టార్గెట్ మచ్చ తెగులు', 'இலக்குப் புள்ளி நோய்', 'ಟಾರ್ಗೆಟ್ ಚುಕ್ಕೆ ರೋಗ'],
    ['Brown spots with faint rings, on leaves all over the plant and on fruit.', 'पूरे पौधे की पत्तियों और फलों पर हल्के छल्लों वाले भूरे धब्बे।',
      'మొక్క అంతటా ఆకులు, కాయలపై మసక వలయాల గోధుమ మచ్చలు.', 'செடி முழுதும் இலை, காய்களில் மங்கிய வளையப் பழுப்புப் புள்ளிகள்.', 'ಗಿಡದ ಎಲ್ಲ ಎಲೆ ಮತ್ತು ಕಾಯಿಗಳಲ್ಲಿ ಮಸುಕು ಉಂಗುರದ ಕಂದು ಚುಕ್ಕೆ.'],
    'fungus', 'moderate', ['removeLeaves', 'airflow', 'baseWater', 'fungicide'], ['rotate', 'debris']),
  Tomato___Tomato_Yellow_Leaf_Curl_Virus: c(
    ['Yellow leaf curl virus', 'पीला पत्ती मरोड़ वायरस', 'పసుపు ఆకు ముడత వైరస్', 'மஞ்சள் இலைச்சுருள் வைரஸ்', 'ಹಳದಿ ಎಲೆ ಮುಟುರು ವೈರಸ್'],
    ['Small leaves cupped upwards with yellow edges, on stunted plants.', 'ऊपर की ओर मुड़ी, पीले किनारे वाली छोटी पत्तियाँ; पौधा बौना।',
      'పసుపు అంచులతో పైకి ముడిచిన చిన్న ఆకులు; మొక్క గిడసబారుతుంది.', 'மஞ்சள் விளிம்புடன் மேல்நோக்கிக் குவிந்த சிறு இலைகள்; குட்டைச் செடி.', 'ಹಳದಿ ಅಂಚಿನ, ಮೇಲಕ್ಕೆ ಮುದುಡಿದ ಸಣ್ಣ ಎಲೆ; ಗಿಡ ಕುಬ್ಜ.'],
    'virus', 'critical', ['noCure', 'pullPlants', 'whitefly', 'neem'], ['resistant', 'cleanSeed', 'onTime']),
  Tomato___Tomato_mosaic_virus: c(
    ['Mosaic virus', 'मोज़ेक वायरस', 'మొజాయిక్ వైరస్', 'மொசைக் வைரஸ்', 'ಮೊಸಾಯಿಕ್ ವೈರಸ್'],
    ['Light and dark green patches; leaves may be narrow or crinkled.', 'हल्के और गहरे हरे चकत्ते; पत्ती पतली या सिकुड़ी हो सकती है।',
      'లేత, ముదురు ఆకుపచ్చ మచ్చలు; ఆకులు సన్నగా లేదా ముడతగా ఉండవచ్చు.', 'வெளிர், அடர் பச்சைத் திட்டுகள்; இலை குறுகியோ சுருங்கியோ இருக்கலாம்.', 'ತಿಳಿ ಮತ್ತು ಗಾಢ ಹಸಿರು ಮಚ್ಚೆ; ಎಲೆ ಕಿರಿದಾಗಿ ಅಥವಾ ಸುಕ್ಕಾಗಿರಬಹುದು.'],
    'virus', 'critical', ['noCure', 'pullPlants', 'tobacco', 'dryWork'], ['resistant', 'cleanSeed']),
  Tomato___healthy: healthy,

  Potato___Early_blight: c(EARLY, EARLY_S, 'fungus', 'moderate', ['removeLeaves', 'baseWater', 'fungicide', 'scout'], ['rotate', 'debris', 'cleanSeed']),
  Potato___Late_blight: c(LATE, LATE_S, 'fungus', 'critical', ['fungicideNow', 'pullPlants', 'hillUp', 'scout'], ['resistant', 'cleanSeed', 'debris']),
  Potato___healthy: healthy,

  'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': c(
    ['Grey leaf spot', 'स्लेटी पत्ती धब्बा', 'బూడిద ఆకుమచ్చ తెగులు', 'சாம்பல் இலைப்புள்ளி', 'ಬೂದು ಎಲೆ ಚುಕ್ಕೆ'],
    ['Narrow, rectangular grey-brown stripes running between the veins.', 'नसों के बीच सीधी, आयताकार स्लेटी-भूरी धारियाँ।',
      'ఈనెల మధ్య సన్నని దీర్ఘచతురస్ర బూడిద-గోధుమ చారలు.', 'நரம்புகளுக்கு இடையே குறுகிய செவ்வக சாம்பல்-பழுப்புக் கோடுகள்.', 'ನರಗಳ ನಡುವೆ ಕಿರಿದಾದ ಆಯತಾಕಾರದ ಬೂದು-ಕಂದು ಪಟ್ಟಿ.'],
    'fungus', 'moderate', ['fungicide', 'scout'], ['rotate', 'debris', 'resistant']),
  'Corn_(maize)___Common_rust_': c(
    ['Common rust', 'रतुआ', 'తుప్పు తెగులు', 'துரு நோய்', 'ತುಕ್ಕು ರೋಗ'],
    ['Small raised, rust-coloured bumps on both sides that leave powder on your finger.', 'दोनों ओर जंग रंग के छोटे उभार, जिनका पाउडर उँगली पर लगता है।',
      'ఆకు రెండు వైపులా తుప్పు రంగు చిన్న బుడిపెలు; పొడి వేలికి అంటుతుంది.', 'இருபுறமும் துரு நிறச் சிறு கொப்புளங்கள்; பொடி விரலில் ஒட்டும்.', 'ಎರಡೂ ಬದಿ ತುಕ್ಕು ಬಣ್ಣದ ಸಣ್ಣ ಉಬ್ಬು; ಪುಡಿ ಬೆರಳಿಗೆ ಅಂಟುತ್ತದೆ.'],
    'fungus', 'moderate', ['scout', 'fungicide'], ['resistant', 'onTime']),
  'Corn_(maize)___Northern_Leaf_Blight': c(
    ['Northern leaf blight', 'उत्तरी पत्ती झुलसा', 'ఆకు ఎండు తెగులు', 'வடக்கு இலைக்கருகல்', 'ಉತ್ತರದ ಎಲೆ ಅಂಗಮಾರಿ'],
    ['Long, cigar-shaped grey-green or tan patches.', 'लंबे, सिगार जैसे स्लेटी-हरे या भूरे धब्बे।',
      'పొడవాటి, చుట్ట ఆకారపు బూడిద-ఆకుపచ్చ లేదా గోధుమ మచ్చలు.', 'நீண்ட, சுருட்டு வடிவ சாம்பல்-பச்சை அல்லது பழுப்புத் திட்டுகள்.', 'ಉದ್ದನೆಯ, ಸಿಗಾರ್ ಆಕಾರದ ಬೂದು-ಹಸಿರು ಅಥವಾ ಕಂದು ಮಚ್ಚೆ.'],
    'fungus', 'critical', ['fungicideNow', 'scout'], ['rotate', 'debris', 'resistant']),
  'Corn_(maize)___healthy': healthy,

  'Pepper,_bell___Bacterial_spot': c(BSPOT, BSPOT_S, 'bacteria', 'moderate', ['removeLeaves', 'copper', 'baseWater', 'dryWork'], ['cleanSeed', 'rotate', 'debris']),
  'Pepper,_bell___healthy': healthy,

  Grape___Black_rot: c(BROT,
    ['Round tan leaf spots with a dark edge. Berries shrivel into black, hard fruit.', 'गहरे किनारे वाले गोल भूरे धब्बे। दाने सिकुड़कर काले, कड़े हो जाते हैं।',
      'ముదురు అంచుతో గుండ్రని గోధుమ మచ్చలు. పండ్లు ముడుచుకుని నల్లగా గట్టిపడతాయి.', 'கரும் விளிம்புடன் வட்டப் பழுப்புப் புள்ளிகள். பழங்கள் சுருங்கிக் கருத்து இறுகும்.', 'ಕಪ್ಪು ಅಂಚಿನ ದುಂಡು ಕಂದು ಚುಕ್ಕೆ. ಹಣ್ಣು ಮುದುಡಿ ಕಪ್ಪಾಗಿ ಗಟ್ಟಿಯಾಗುತ್ತದೆ.'],
    'fungus', 'critical', ['fungicideNow', 'pruneWood', 'airflow'], ['debris', 'resistant']),
  'Grape___Esca_(Black_Measles)': c(
    ['Esca (black measles)', 'एस्का (काला खसरा)', 'ఎస్కా తెగులు', 'எஸ்கா நோய்', 'ಎಸ್ಕಾ ರೋಗ'],
    ['Tiger stripes: brown and yellow bands between green veins.', 'बाघ जैसी धारियाँ: हरी नसों के बीच भूरी और पीली पट्टियाँ।',
      'పులి చారలు: ఆకుపచ్చ ఈనెల మధ్య గోధుమ, పసుపు పట్టీలు.', 'புலிக் கோடுகள்: பச்சை நரம்புகளுக்கு இடையே பழுப்பு, மஞ்சள் பட்டைகள்.', 'ಹುಲಿ ಪಟ್ಟೆ: ಹಸಿರು ನರಗಳ ನಡುವೆ ಕಂದು ಮತ್ತು ಹಳದಿ ಪಟ್ಟಿ.'],
    'fungus', 'moderate', ['pruneWood', 'dryWork', 'evenWater'], ['cleanSeed']),
  'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': c(
    ['Leaf blight', 'पत्ती झुलसा', 'ఆకు ఎండు తెగులు', 'இலைக்கருகல்', 'ಎಲೆ ಅಂಗಮಾರಿ'],
    ['Irregular dark red-brown patches that join up and dry the leaf.', 'टेढ़े-मेढ़े गहरे लाल-भूरे धब्बे, जो जुड़कर पत्ती सुखा देते हैं।',
      'అస్తవ్యస్తమైన ముదురు ఎరుపు-గోధుమ మచ్చలు కలిసి ఆకును ఎండిస్తాయి.', 'ஒழுங்கற்ற கருஞ்சிவப்பு-பழுப்புத் திட்டுகள் இணைந்து இலையைக் காய்க்கும்.', 'ಅನಿಯಮಿತ ಕೆಂಪು-ಕಂದು ಮಚ್ಚೆಗಳು ಸೇರಿ ಎಲೆ ಒಣಗಿಸುತ್ತವೆ.'],
    'fungus', 'moderate', ['removeLeaves', 'airflow', 'fungicide'], ['debris']),
  Grape___healthy: healthy,

  'Orange___Haunglongbing_(Citrus_greening)': c(
    ['Citrus greening (HLB)', 'सिट्रस ग्रीनिंग (HLB)', 'సిట్రస్ గ్రీనింగ్ (HLB)', 'சிட்ரஸ் பச்சை நோய் (HLB)', 'ಸಿಟ್ರಸ್ ಗ್ರೀನಿಂಗ್ (HLB)'],
    ['Blotchy yellow that differs on each half of the leaf. Fruit small and lopsided.', 'पत्ती के दोनों हिस्सों पर अलग-अलग पीले चकत्ते। फल छोटे और टेढ़े।',
      'ఆకు రెండు సగాలపై వేర్వేరుగా పసుపు మచ్చలు. కాయలు చిన్నగా, వంకరగా.', 'இலையின் இரு பாதியிலும் வேறுபட்ட மஞ்சள் திட்டு. பழம் சிறிதாக, கோணலாக.', 'ಎಲೆಯ ಎರಡು ಭಾಗದಲ್ಲಿ ಬೇರೆ ಬೇರೆ ಹಳದಿ ಮಚ್ಚೆ. ಹಣ್ಣು ಸಣ್ಣ, ಓರೆ.'],
    'bacteria', 'critical', ['hlb', 'psyllid', 'scout'], ['cleanSeed']),

  Apple___Apple_scab: c(
    ['Apple scab', 'सेब का स्कैब', 'ఆపిల్ స్కాబ్', 'ஆப்பிள் பொருக்கு நோய்', 'ಸೇಬು ಸ್ಕ್ಯಾಬ್'],
    ['Olive-green to black velvety spots on leaves; rough, corky spots on fruit.', 'पत्तियों पर जैतूनी से काले मखमली धब्बे; फल पर खुरदरे धब्बे।',
      'ఆకులపై ఆలివ్ నుంచి నలుపు మఖమల్ మచ్చలు; కాయపై గరుకు మచ్చలు.', 'இலைகளில் ஆலிவ்-கருப்பு வெல்வெட் புள்ளிகள்; பழத்தில் சொரசொரப்பான புள்ளிகள்.', 'ಎಲೆಯಲ್ಲಿ ಆಲಿವ್-ಕಪ್ಪು ಮಖಮಲ್ ಚುಕ್ಕೆ; ಹಣ್ಣಿನಲ್ಲಿ ಒರಟು ಚುಕ್ಕೆ.'],
    'fungus', 'moderate', ['removeLeaves', 'airflow', 'fungicide'], ['debris', 'resistant']),
  Apple___Black_rot: c(BROT,
    ['Purple-edged brown spots that look like a frog\'s eye; rotting fruit.', 'मेंढक की आँख जैसे, बैंगनी किनारे वाले भूरे धब्बे; फल सड़ते हैं।',
      'కప్ప కన్నులాంటి, ఊదా అంచున్న గోధుమ మచ్చలు; కాయలు కుళ్లుతాయి.', 'தவளைக் கண் போன்ற, ஊதா விளிம்புப் பழுப்புப் புள்ளி; பழம் அழுகும்.', 'ಕಪ್ಪೆ ಕಣ್ಣಿನಂತಹ, ನೇರಳೆ ಅಂಚಿನ ಕಂದು ಚುಕ್ಕೆ; ಹಣ್ಣು ಕೊಳೆಯುತ್ತದೆ.'],
    'fungus', 'moderate', ['pruneWood', 'removeLeaves', 'fungicide'], ['debris']),
  Apple___Cedar_apple_rust: c(
    ['Cedar apple rust', 'सेब का रतुआ', 'ఆపిల్ తుప్పు తెగులు', 'ஆப்பிள் துரு நோய்', 'ಸೇಬು ತುಕ್ಕು ರೋಗ'],
    ['Bright yellow-orange spots on top of the leaf.', 'पत्ती के ऊपर चमकीले पीले-नारंगी धब्बे।', 'ఆకు పైన ప్రకాశవంతమైన పసుపు-నారింజ మచ్చలు.', 'இலை மேல் பளிச்சென்ற மஞ்சள்-ஆரஞ்சுப் புள்ளிகள்.', 'ಎಲೆ ಮೇಲೆ ಹೊಳೆಯುವ ಹಳದಿ-ಕಿತ್ತಳೆ ಚುಕ್ಕೆ.'],
    'fungus', 'moderate', ['fungicide', 'juniper', 'scout'], ['resistant']),
  Apple___healthy: healthy,

  Squash___Powdery_mildew: c(MILDEW, MILDEW_S, 'fungus', 'moderate', ['removeLeaves', 'airflow', 'neem', 'fungicide'], ['resistant', 'debris']),
  'Cherry_(including_sour)___Powdery_mildew': c(MILDEW, MILDEW_S, 'fungus', 'moderate', ['pruneWood', 'airflow', 'fungicide'], ['debris']),
  'Cherry_(including_sour)___healthy': healthy,
  Strawberry___Leaf_scorch: c(
    ['Leaf scorch', 'पत्ती झुलसन', 'ఆకు మాడు తెగులు', 'இலைத் தீய்ச்சல்', 'ಎಲೆ ಸುಡು ರೋಗ'],
    ['Many small purple spots that join until the leaf looks burnt.', 'कई छोटे बैंगनी धब्बे, जो जुड़कर पत्ती को जली हुई बना देते हैं।',
      'చిన్న ఊదా మచ్చలు కలిసి ఆకు మాడినట్లు కనిపిస్తుంది.', 'சிறு ஊதாப் புள்ளிகள் இணைந்து இலை எரிந்ததுபோல் தோன்றும்.', 'ಸಣ್ಣ ನೇರಳೆ ಚುಕ್ಕೆಗಳು ಸೇರಿ ಎಲೆ ಸುಟ್ಟಂತೆ ಕಾಣುತ್ತದೆ.'],
    'fungus', 'moderate', ['removeLeaves', 'baseWater', 'airflow', 'fungicide'], ['cleanSeed', 'debris']),
  Strawberry___healthy: healthy,
  Peach___Bacterial_spot: c(BSPOT, BSPOT_S, 'bacteria', 'moderate', ['copper', 'airflow', 'dryWork'], ['resistant', 'debris']),
  Peach___healthy: healthy,
  Soybean___healthy: healthy,
  Blueberry___healthy: healthy,
  Raspberry___healthy: healthy,
}

export const cropOf = (id: string) => id.split('___')[0]
/** Crops whose training photos include no healthy leaf, so the app must not imply it can clear one. */
export const NO_HEALTHY = new Set(Object.keys(CROPS).filter((k) => !(`${k}___healthy` in CONDITIONS)))
/** Crops the model only knows as healthy: it can recognise the leaf but not name a disease. */
export const ONLY_HEALTHY = new Set(Object.keys(CROPS).filter((k) =>
  Object.keys(CONDITIONS).filter((d) => cropOf(d) === k).every((d) => d.endsWith('healthy'))))
