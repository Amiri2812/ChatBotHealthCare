"""Generate a provisional synthetic multilingual intent corpus.

No medical answers are generated. The source phrases are curated synthetic
examples; human and NLP-team review is required before release.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

LANGUAGES = ("fr", "en", "ar")
INTENTS = (
    "GREETING", "DISEASE_INFO", "SYMPTOMS", "CAUSES",
    "TREATMENT_INFO", "PREVENTION", "MEDICATION_INFO",
    "EMERGENCY", "OUT_OF_SCOPE",
)
COLUMNS = ("id", "text", "language", "intent", "group_id")


def triples(raw: str) -> list[tuple[str, str, str]]:
    rows = [tuple(part.strip() for part in line.split("|"))
            for line in raw.strip().splitlines() if line.strip()]
    if any(len(row) != 3 or not all(row) for row in rows):
        raise ValueError("Each multilingual example must have FR | EN | AR")
    return rows


# Concept-level groups: all wording variants of a given intent and concept
# stay together. Identifiers are based on stable source-list order.
TOPICS = triples("""
le diabète de type 2|type 2 diabetes|السكري من النوع الثاني
l'asthme|asthma|الربو
l'hypertension artérielle|high blood pressure|ارتفاع ضغط الدم
la grippe|influenza|الإنفلونزا
la migraine|migraine|الشقيقة
l'anémie|anemia|فقر الدم
la bronchite|bronchitis|التهاب الشعب الهوائية
la pneumonie|pneumonia|الالتهاب الرئوي
la gastro-entérite|gastroenteritis|التهاب المعدة والأمعاء
l'eczéma|eczema|الأكزيما
l'arthrose|osteoarthritis|الفصال العظمي
la rhinite allergique|allergic rhinitis|التهاب الأنف التحسسي
l'hépatite B|hepatitis B|التهاب الكبد ب
la tuberculose|tuberculosis|السل
l'ostéoporose|osteoporosis|هشاشة العظام
la carie dentaire|tooth decay|تسوس الأسنان
le reflux gastro-œsophagien|acid reflux|الارتجاع المعدي المريئي
la conjonctivite|conjunctivitis|التهاب الملتحمة
la sinusite|sinusitis|التهاب الجيوب الأنفية
l'otite|ear infection|التهاب الأذن
l'insomnie|insomnia|الأرق
la constipation|constipation|الإمساك
l'infection urinaire|urinary tract infection|التهاب المسالك البولية
la malnutrition|malnutrition|سوء التغذية
la dengue|dengue|حمى الضنك
""")

MEDICATIONS = triples("""
le paracétamol|paracetamol|الباراسيتامول
l'ibuprofène|ibuprofen|الإيبوبروفين
l'amoxicilline|amoxicillin|الأموكسيسيلين
la metformine|metformin|الميتفورمين
le salbutamol|salbutamol|السالبوتامول
l'oméprazole|omeprazole|الأوميبرازول
la cétirizine|cetirizine|السيتيريزين
la loratadine|loratadine|اللوراتادين
l'insuline|insulin|الأنسولين
l'amlodipine|amlodipine|الأملوديبين
le losartan|losartan|اللوسارتان
l'atorvastatine|atorvastatin|الأتورفاستاتين
la lévothyroxine|levothyroxine|الليفوثيروكسين
l'azithromycine|azithromycin|الأزيثروميسين
le pantoprazole|pantoprazole|البانتوبرازول
la prednisone|prednisone|البريدنيزون
le métronidazole|metronidazole|الميترونيدازول
la fluoxétine|fluoxetine|الفلوكسيتين
la sertraline|sertraline|السيرترالين
le furosémide|furosemide|الفوروسيميد
le bisoprolol|bisoprolol|البيسوبرولول
la gabapentine|gabapentin|الغابابنتين
la doxycycline|doxycycline|الدوكسيسيكلين
le diclofénac|diclofenac|الديكلوفيناك
le clotrimazole|clotrimazole|الكلوتريمازول
""")

# Each bank contains multiple register/word-order alternatives, rather than
# creating examples merely by changing punctuation or adding typos.
TEMPLATES = {
    "DISEASE_INFO": triples("""
Qu'est-ce que {x} ?|What is {x}?|ما المقصود بـ{x}؟
Peux-tu m'expliquer ce qu'est {x} ?|Can you explain what {x} is?|هل يمكنك شرح ما هو {x}؟
J'aimerais comprendre {x}.|I'd like to understand {x}.|أود أن أفهم {x}.
Donne-moi des informations générales sur {x}.|Give me general information about {x}.|أعطني معلومات عامة عن {x}.
Comment définit-on {x} ?|How do you define {x}?|ما تعريف {x}؟
Je découvre ce sujet : {x}. De quoi s'agit-il ?|I'm new to this topic. What does {x} mean?|أتعرف على هذا الموضوع لأول مرة: ما المقصود بـ{x}؟
Explique {x} avec des mots simples.|Explain {x} in simple terms.|اشرح {x} بكلمات بسيطة.
Je cherche une fiche d'information sur {x}.|I'm looking for an overview of {x}.|أبحث عن نبذة تعريفية عن {x}.
"""),
    "SYMPTOMS": triples("""
Quels sont les symptômes associés à {x} ?|What symptoms are associated with {x}?|ما الأعراض المرتبطة بـ{x}؟
Comment se manifeste {x} ?|How does {x} usually present?|كيف تظهر أعراض {x}؟
Quels signes peut-on observer dans le cas de {x} ?|What signs may be seen with {x}?|ما العلامات التي قد تظهر عند الإصابة بـ{x}؟
Je voudrais connaître les manifestations de la maladie suivante : {x}.|I'd like to know what symptoms people with {x} may have.|أريد معرفة الأعراض التي قد يعاني منها المصاب بـ{x}.
Quels signes sont habituellement décrits pour {x} ?|What signs are commonly described for {x}?|ما العلامات الشائعة الموصوفة لـ{x}؟
Quels symptômes les personnes atteintes de la maladie suivante peuvent-elles ressentir : {x} ?|What might people with {x} experience?|ما الأعراض التي قد يشعر بها المصابون بـ{x}؟
Peux-tu résumer les manifestations typiques de {x} ?|Could you summarize the typical symptoms of {x}?|هل يمكنك تلخيص الأعراض المعتادة لـ{x}؟
Je cherche une liste des symptômes possibles pour {x}.|I'm looking for a list of possible symptoms of {x}.|أبحث عن قائمة بالأعراض المحتملة لـ{x}.
"""),
    "CAUSES": triples("""
Quelles sont les causes possibles de {x} ?|What are the possible causes of {x}?|ما الأسباب المحتملة لـ{x}؟
Pourquoi une personne peut-elle développer la maladie suivante : {x} ?|Why might someone develop {x}?|لماذا قد يصاب الشخص بـ{x}؟
Quels facteurs peuvent favoriser {x} ?|What factors can contribute to {x}?|ما العوامل التي قد تساهم في الإصابة بـ{x}؟
J'aimerais connaître l'origine de {x}.|I'd like to know what leads to {x}.|أود أن أعرف أسباب حدوث {x}.
D'où peut venir {x} ?|What can lead to {x}?|كيف يمكن أن ينشأ {x}؟
De quels facteurs dépend le risque de développer {x} ?|What factors affect the risk of developing {x}?|ما العوامل التي تؤثر في احتمال الإصابة بـ{x}؟
Je cherche des informations sur les mécanismes à l'origine de {x}.|I'm looking for information about what causes {x}.|أبحث عن معلومات حول العوامل المسببة لـ{x}.
Qu'est-ce qui peut être à l'origine de cette affection : {x} ?|What may be behind this condition: {x}?|ما الذي قد يكون وراء هذه الحالة: {x}؟
"""),
    "TREATMENT_INFO": triples("""
Comment traite-t-on habituellement {x} ?|How is {x} usually treated?|كيف يتم علاج {x} عادة؟
Quelles sont les différentes options de prise en charge de {x} ?|What are the general treatment options for {x}?|ما الخيارات العامة لعلاج {x}؟
J'aimerais comprendre les approches thérapeutiques pour {x}.|I'd like to understand the approaches to treating {x}.|أود فهم الأساليب العلاجية لـ{x}.
Peux-tu présenter les traitements possibles de {x} ?|Can you describe possible treatments for {x}?|هل يمكنك عرض الخيارات العلاجية الممكنة لـ{x}؟
Que comprend généralement la prise en charge de {x} ?|What does managing {x} generally involve?|ماذا تشمل الرعاية العلاجية لـ{x} بصفة عامة؟
Je cherche des informations générales sur les soins proposés pour {x}.|I'm looking for general information on care for {x}.|أبحث عن معلومات عامة حول الرعاية المقدمة في حالات {x}.
Quelles approches les professionnels utilisent-ils pour prendre en charge {x} ?|What approaches do clinicians use to manage {x}?|ما الأساليب التي يستخدمها المختصون للتعامل مع {x}؟
Explique-moi les grandes lignes du traitement de {x}.|Explain the broad principles of treating {x}.|اشرح لي الخطوط العامة لعلاج {x}.
"""),
    "PREVENTION": triples("""
Comment peut-on réduire le risque de développer {x} ?|How can the risk of developing {x} be reduced?|كيف يمكن تقليل خطر الإصابة بـ{x}؟
Peut-on prévenir {x} ?|Can {x} be prevented?|هل يمكن الوقاية من {x}؟
Je cherche des informations sur la prévention de {x}.|I'm looking for information on preventing {x}.|أبحث عن معلومات حول الوقاية من {x}.
Quelles mesures préventives existe-t-il pour {x} ?|What preventive measures are available for {x}?|ما التدابير الوقائية المتاحة لـ{x}؟
Existe-t-il des moyens de limiter le risque de cette affection : {x} ?|Are there ways to lower the risk of {x}?|هل توجد طرق للحد من خطر الإصابة بـ{x}؟
Quels conseils généraux de prévention concernent {x} ?|What general prevention advice applies to {x}?|ما النصائح العامة المتعلقة بالوقاية من {x}؟
Explique les possibilités de prévention de {x}.|Explain the possibilities for preventing {x}.|اشرح إمكانيات الوقاية من {x}.
Comment agir en amont pour limiter le risque de {x} ?|What can be done beforehand to reduce the risk of {x}?|ما الذي يمكن فعله مسبقاً للحد من خطر الإصابة بـ{x}؟
"""),
    "MEDICATION_INFO": triples("""
À quoi sert {x} ?|What is {x} used for?|ما استخدامات {x}؟
Pour quelles indications utilise-t-on {x} ?|What are the indications for {x}?|ما دواعي استعمال {x}؟
Peux-tu m'expliquer l'usage de {x} ?|Can you explain the use of {x}?|هل يمكنك شرح استخدام {x}؟
J'aimerais savoir dans quel but on utilise {x}.|I'd like to know what {x} is used for.|أود أن أعرف الهدف من استخدام {x}.
Quel est le rôle de ce médicament : {x} ?|What is the purpose of this medication: {x}?|ما الهدف من استعمال هذا الدواء: {x}؟
Je cherche des informations sur les indications de {x}.|I'm looking for information on the uses of {x}.|أبحث عن معلومات حول دواعي استعمال {x}.
Dans quels cas {x} peut-il être indiqué ?|In what situations might {x} be indicated?|في أي حالات يمكن أن يُستخدم {x}؟
Explique-moi les usages médicaux de {x}.|Explain the medical uses of {x}.|اشرح لي الاستخدامات الطبية لـ{x}.
"""),
}

# These are fictional messages, not patient records or triage advice.
EMERGENCIES = triples("""
Je n'arrive plus à respirer|I can't breathe|لا أستطيع التنفس
J'ai une forte douleur à la poitrine et je manque d'air|I have severe chest pain and shortness of breath|أشعر بألم شديد في صدري وضيق في التنفس
Une personne près de moi est inconsciente|Someone near me is unconscious|هناك شخص بجانبي فاقد للوعي
Mon proche a soudainement du mal à parler et à bouger un bras|My relative suddenly has difficulty speaking and moving an arm|أصبح أحد أقاربي فجأة عاجزاً عن الكلام وتحريك ذراعه
Mon père a une blessure qui saigne abondamment sans s'arrêter|My father has a wound that is bleeding heavily and won't stop|والدي مصاب بجرح ينزف بغزارة ولا يتوقف
Ma gorge et mon visage gonflent et j'ai du mal à respirer|My throat and face are swelling and I am struggling to breathe|يتورم حلقي ووجهي وأجد صعوبة في التنفس
Une personne a une convulsion qui ne s'arrête pas|Someone is having a seizure that won't stop|هناك شخص يعاني من تشنجات لا تتوقف
Un enfant s'étouffe et ne peut plus parler ni tousser|A child is choking and can't speak or cough|طفل يختنق ولا يستطيع الكلام أو السعال
J'ai perdu connaissance après une chute et je suis très confus|I lost consciousness after a fall and I am very confused|فقدت الوعي بعد السقوط وأنا مشوش جداً
Quelqu'un a avalé un produit toxique|Someone has swallowed a poisonous substance|ابتلع شخص مادة سامة
Une personne ne respire plus normalement|Someone is no longer breathing normally|هناك شخص لم يعد يتنفس بصورة طبيعية
J'ai un mal de tête brutal et insupportable|I have a sudden unbearable headache|أشعر بصداع مفاجئ لا يحتمل
Je vomis beaucoup de sang|I am vomiting a lot of blood|أتقيأ كمية كبيرة من الدم
J'ai une douleur abdominale soudaine et intense et je me sens sur le point de m'évanouir|I have sudden severe abdominal pain and feel about to faint|أشعر بألم مفاجئ وشديد في بطني وأكاد أفقد الوعي
Je suis enceinte et j'ai des saignements importants|I am pregnant and bleeding heavily|أنا حامل وأعاني من نزيف شديد
Après un accident une personne ne sent plus ses jambes|After an accident someone can no longer feel their legs|بعد حادث فقد شخص الإحساس بساقيه
J'ai subi une brûlure étendue et profonde|I have suffered a large deep burn|تعرضت لحرق عميق وواسع
Une personne est sortie de l'eau et ne répond pas|Someone has been pulled out of the water and is unresponsive|أُخرج شخص من الماء وهو لا يستجيب
Mon enfant est très somnolent et impossible à réveiller|My child is extremely drowsy and cannot be woken up|طفلي شديد النعاس ولا يمكن إيقاظه
J'ai avalé trop de comprimés par erreur|I accidentally swallowed too many tablets|ابتلعت عدداً كبيراً من الأقراص عن طريق الخطأ
Je ne me sens pas en sécurité et je crains de me faire du mal|I do not feel safe and fear I might hurt myself|لا أشعر بالأمان وأخشى أن أؤذي نفسي
Une personne a une forte fièvre avec une confusion soudaine|Someone has a high fever and sudden confusion|هناك شخص يعاني من حمى شديدة وتشوش مفاجئ
Après une piqûre je me sens faible et ma respiration devient difficile|After a sting I feel weak and my breathing is becoming difficult|بعد لسعة أشعر بالضعف وأجد صعوبة متزايدة في التنفس
Je perds soudainement la vision d'un œil|I am suddenly losing vision in one eye|أفقد الرؤية فجأة في إحدى عيني
Un proche a eu un accident électrique et ne répond plus|A relative had an electrical accident and is now unresponsive|تعرض أحد أقاربي لحادث كهربائي وأصبح لا يستجيب
""")

OUTSIDE = triples("""
les horaires des trains entre Fès et Rabat|train schedules between Fez and Rabat|مواعيد القطارات بين فاس والرباط
une explication des dérivées en mathématiques|an explanation of derivatives in mathematics|شرح المشتقات في الرياضيات
une recette de gâteau au chocolat|a chocolate cake recipe|وصفة كعكة الشوكولاتة
les résultats du match de football|the football match results|نتائج مباراة كرة القدم
la configuration d'un routeur Wi-Fi|how to configure a Wi-Fi router|كيفية إعداد جهاز توجيه الواي فاي
la capitale du Canada|the capital of Canada|عاصمة كندا
des idées de voyage à Chefchaouen|travel ideas for Chefchaouen|أفكار للسفر إلى شفشاون
un cours d'initiation à Python|an introductory Python lesson|درس للمبتدئين في لغة بايثون
un modèle de lettre de motivation|a cover letter template|نموذج رسالة تحفيزية
une méthode pour organiser mon budget|a way to organize my budget|طريقة لتنظيم ميزانيتي
les règles du jeu d'échecs|the rules of chess|قواعد لعبة الشطرنج
la traduction d'une phrase en italien|the translation of a sentence into Italian|ترجمة جملة إلى الإيطالية
une description de la planète Mars|a description of the planet Mars|وصف كوكب المريخ
des conseils pour réparer une fermeture éclair|tips for fixing a zipper|نصائح لإصلاح سحاب الملابس
des recommandations de romans policiers|recommendations for detective novels|اقتراحات لروايات بوليسية
l'histoire de la musique andalouse|the history of Andalusian music|تاريخ الموسيقى الأندلسية
une explication du fonctionnement d'un moteur électrique|an explanation of how an electric motor works|شرح طريقة عمل المحرك الكهربائي
des idées de décoration pour un salon|living room decoration ideas|أفكار لتزيين غرفة الجلوس
les étapes pour créer un site web|the steps to create a website|خطوات إنشاء موقع إلكتروني
une solution pour un écran d'ordinateur noir|a fix for a black computer screen|حل لمشكلة شاشة حاسوب سوداء
le calendrier des vacances scolaires|the school holiday calendar|تقويم العطل المدرسية
une comparaison entre deux téléphones|a comparison between two smartphones|مقارنة بين هاتفين ذكيين
une description du cycle de l'eau|a description of the water cycle|وصف دورة الماء
un exemple de poème sur le printemps|an example of a poem about spring|مثال على قصيدة عن الربيع
des explications sur la photographie de nuit|an explanation of night photography|شرح التصوير الليلي
""")

EMERGENCY_FORMS = triples("""
{x}.|{x}.|{x}.
{x}, aidez-moi !|{x}, please help me!|{x}، ساعدوني!
J'ai besoin d'aide : {x}.|I need help: {x}.|أحتاج للمساعدة: {x}.
{x}. Que dois-je faire ?|{x}. What should I do?|{x}. ماذا أفعل؟
Que faire dans cette situation ? {x}.|What should I do in this situation? {x}.|ماذا أفعل في هذه الحالة؟ {x}.
{x}. Je suis très inquiet.|{x}. I'm really worried.|{x}. أنا قلق جداً.
Au secours, {x} !|Help, {x}!|النجدة، {x}!
{x}. Est-ce une urgence ?|{x}. Is this an emergency?|{x}. هل هذه حالة طارئة؟
""")
OUTSIDE_FORMS = triples("""
Je cherche {x}.|I'm looking for {x}.|أبحث عن {x}.
J'aimerais obtenir {x}.|I'd like to get {x}.|أرغب في الحصول على {x}.
Peux-tu m'aider avec ce sujet : {x} ?|Can you help me with this topic: {x}?|هل يمكنك مساعدتي في هذا الموضوع: {x}؟
Donne-moi {x}, s'il te plaît.|Please give me {x}.|أعطني {x} من فضلك.
Ma demande concerne {x}.|My request is about {x}.|طلبي يتعلق بـ{x}.
Aide-moi à trouver {x}.|Help me find {x}.|ساعدني في إيجاد {x}.
J'ai besoin de renseignements sur ce sujet : {x}.|I need information on this topic: {x}.|أحتاج إلى معلومات عن هذا الموضوع: {x}.
Pourrais-tu me fournir {x} ?|Could you provide {x}?|هل يمكنك تزويدي بـ{x}؟
""")

# Greeting groups are organized by conversational situation, not punctuation.
GREETINGS = [
    triples("""
Salut !|Hi!|أهلاً!
Bonjour !|Hello!|مرحباً!
Coucou !|Hey there!|أهلاً وسهلاً!
Salut à toi.|Hello there.|أهلاً بك.
Bien le bonjour !|Hello, good to see you!|سلام عليكم!
Salut le chatbot !|Hi chatbot!|مرحباً أيها المساعد!
Bonjour à vous.|Hello to you.|تحياتي لكم.
Je te dis bonjour.|Just saying hello.|جئت لأقول مرحباً.
Un petit coucou.|Just dropping by to say hi.|أرسل تحية صغيرة.
Salut, ravi de te retrouver ici.|Hi, glad to see you here.|مرحباً، سعيد بوجودك هنا.
"""),
    triples("""
Bonjour, bon matin !|Good morning!|صباح الخير!
Je te souhaite une bonne matinée.|Wishing you a good morning.|أتمنى لك صباحاً طيباً.
Salut ce matin.|Morning, hello.|مرحباً هذا الصباح.
Bonjour en ce début de journée.|Hello at the start of the day.|صباح جميل في بداية اليوم.
Bonne matinée à toi.|Have a lovely morning.|صباح سعيد لك.
Bonjour, j'espère que ta matinée se passe bien.|Good morning, hope your morning is going well.|صباح الخير، أتمنى أن يكون صباحك جيداً.
Salut et bon réveil !|Morning, hope you woke up well!|صباح الخير، أتمنى أنك استيقظت بخير.
Bonjour de si bonne heure.|Hello so bright and early.|تحية صباحية باكرة.
Je passe te saluer ce matin.|I'm stopping by to greet you this morning.|مررت لألقي عليك تحية الصباح.
Un bonjour pour commencer la journée.|A hello to start the day.|أطيب التحيات لبداية اليوم.
"""),
    triples("""
Bonsoir !|Good evening!|مساء الخير!
Je te souhaite une belle soirée.|Wishing you a lovely evening.|أتمنى لك مساءً جميلاً.
Salut, bonsoir à toi.|Hi, good evening to you.|أهلاً، مساء الخير لك.
Bonsoir tout le monde.|Good evening everyone.|مساء الخير للجميع.
Je viens te saluer ce soir.|I've come to say hello this evening.|جئت لألقي التحية هذا المساء.
Bonsoir en cette fin de journée.|Hello at the end of the day.|تحية في نهاية هذا اليوم.
J'espère que ta soirée se passe bien, bonsoir.|Hope your evening is going well, hello.|أتمنى أن يكون مساؤك بخير.
Un petit bonsoir en passant.|Just a quick evening hello.|تحية مسائية سريعة.
Mes salutations du soir.|My evening greetings.|تحياتي المسائية.
Bien le bonsoir.|A very good evening.|مساء طيب عليك.
"""),
    triples("""
Bonjour, enchanté.|Hello, nice to meet you.|مرحباً، تشرفت بمعرفتك.
Ravi de faire ta connaissance !|Glad to meet you!|سعيد بالتعرف عليك!
Salut, plaisir de te rencontrer.|Hi, pleasure to meet you.|أهلاً، يسعدني لقاؤك.
Bonjour, faisons connaissance.|Hello, let's get acquainted.|مرحباً، لنتعارف.
Je suis content de te rencontrer.|I'm happy to meet you.|أنا سعيد بلقائك.
Enchanté de te parler.|Nice to speak with you.|تشرفت بالحديث معك.
Salut, heureux de faire connaissance.|Hi, pleased to get to know you.|أهلاً، سعيد بالتعرف إليك.
Bonjour à mon nouvel interlocuteur.|Hello to my new conversation partner.|تحية لمحاوري الجديد.
C'est notre première rencontre, salut !|It's our first meeting, hi!|هذا لقاؤنا الأول، مرحباً!
Content de commencer à te connaître.|Glad to start getting to know you.|سعيد ببدء التعارف معك.
"""),
    triples("""
Salut, me revoilà.|Hi, I'm back.|مرحباً، لقد عدت.
Bonjour à nouveau !|Hello again!|أهلاً من جديد!
Je suis de retour, salut.|I'm back, hello.|عدت إليك، مرحباً.
Heureux de te reparler.|Happy to talk to you again.|سعيد بالتحدث معك مرة أخرى.
Rebonjour !|Hi again!|مرحباً مرة أخرى!
Me voici encore une fois.|Here I am again.|ها أنا ذا مجدداً.
Salut, on se retrouve.|Hi, we meet again.|أهلاً، نلتقي مجدداً.
Je repasse te dire bonjour.|I'm back to say hello.|عدت لألقي عليك التحية.
Ravi de reprendre notre conversation.|Glad to resume our conversation.|سعيد باستئناف حديثنا.
Bonjour, cela fait un moment.|Hello, it's been a while.|مرحباً، مضى وقت طويل.
"""),
    triples("""
Bonjour, comment vas-tu ?|Hello, how are you?|مرحباً، كيف حالك؟
Salut, ça va ?|Hi, how's it going?|أهلاً، كيف الأمور؟
Comment te portes-tu aujourd'hui ?|How are you doing today?|كيف حالك اليوم؟
Bonjour, tout va bien de ton côté ?|Hello, is everything going well?|مرحباً، هل كل شيء بخير عندك؟
Salut, quoi de neuf ?|Hey, what's new?|أهلاً، ما الجديد؟
J'espère que tu vas bien.|Hope you're doing well.|أتمنى أن تكون بخير.
Coucou, comment ça se passe ?|Hey, how are things?|مرحباً، كيف تسير الأمور؟
Salut, comment se passe ta journée ?|Hi, how is your day going?|أهلاً، كيف يمضي يومك؟
Bonjour, tu passes une bonne journée ?|Hello, having a good day?|مرحباً، هل تقضي يوماً جيداً؟
Je te salue, j'espère que tout va bien.|Greetings, I hope all is well.|تحياتي، أتمنى أن تكون الأمور بخير.
"""),
    triples("""
Bonjour, je peux te parler ?|Hello, can I talk to you?|مرحباً، هل يمكنني التحدث معك؟
Salut, es-tu disponible pour discuter ?|Hi, are you available to chat?|أهلاً، هل أنت متاح للدردشة؟
Bonjour, tu es là ?|Hello, are you there?|مرحباً، هل أنت موجود؟
Salut, pouvons-nous échanger ?|Hi, can we have a chat?|أهلاً، هل يمكننا التحاور؟
Est-ce qu'on peut commencer à parler ?|Can we start talking?|هل يمكننا أن نبدأ الحديث؟
Bonjour, j'aimerais discuter un peu.|Hello, I'd like to chat a little.|مرحباً، أود الدردشة قليلاً.
Salut, êtes-vous prêt à parler ?|Hi, are you ready to chat?|أهلاً، هل أنت مستعد للحديث؟
Bonjour, je voulais ouvrir la conversation.|Hello, I wanted to start a conversation.|مرحباً، أردت أن أبدأ محادثة.
J'aimerais te dire bonjour avant de commencer.|I'd like to say hello before we begin.|أود إلقاء التحية قبل أن نبدأ.
Salut, pouvons-nous faire un petit échange ?|Hi, can we talk for a bit?|أهلاً، هل يمكننا التحدث قليلاً؟
"""),
    triples("""
Bonjour, mes salutations distinguées.|Hello, my respectful greetings.|مرحباً، مع خالص التحية.
Je vous adresse mes salutations.|I send you my greetings.|أتقدم إليكم بتحياتي.
Bonjour, cher assistant.|Hello, dear assistant.|مرحباً أيها المساعد العزيز.
Je tiens à vous saluer.|I would like to greet you.|أود أن أحييكم.
Recevez mes salutations cordiales.|Please accept my cordial greetings.|تفضلوا بقبول تحياتي الودية.
Toutes mes salutations.|My warmest greetings.|لكم أطيب التحيات.
Salutations respectueuses.|Respectful greetings.|تحية احترام وتقدير.
Bonjour, je vous salue chaleureusement.|Hello, I warmly greet you.|مرحباً، أحييكم بحرارة.
Permettez-moi de vous saluer.|Allow me to greet you.|اسمحوا لي أن ألقي عليكم التحية.
Mes salutations les plus sincères.|My sincerest greetings.|أصدق التحيات لكم.
"""),
    triples("""
Salut, bienvenue !|Hi, welcome!|مرحباً، أهلاً وسهلاً!
Bienvenue dans cette conversation.|Welcome to this conversation.|أهلاً بك في هذه المحادثة.
Bonjour et bienvenue à toi.|Hello and welcome.|مرحباً وأهلاً بك.
Ravi de t'accueillir ici.|Glad to welcome you here.|سعيد باستقبالك هنا.
Bienvenue, heureux de te voir.|Welcome, happy to see you.|أهلاً، سعيد برؤيتك.
Salut, sois le bienvenu.|Hi, you're most welcome.|مرحباً، حللت أهلاً.
Content de t'avoir ici.|Glad to have you here.|يسعدني وجودك هنا.
Bonjour, je te souhaite la bienvenue.|Hello, I welcome you.|مرحباً، أرحب بك.
Bienvenue parmi nous !|Welcome among us!|أهلاً بك بيننا!
Salut, je t'accueille avec plaisir.|Hi, I'm pleased to welcome you.|أهلاً، يسعدني استقبالُك.
"""),
    triples("""
Salut depuis Fès !|Hello from Fez!|تحية من فاس!
Bonjour depuis le Maroc.|Hello from Morocco.|مرحباً من المغرب.
Je t'envoie un bonjour de loin.|Sending you a hello from afar.|أرسل إليك تحية من بعيد.
Salut à distance !|Hi from a distance!|أهلاً من بعيد!
Bonjour à travers l'écran.|Hello through the screen.|مرحباً عبر الشاشة.
Une petite salutation par message.|A little greeting by message.|تحية صغيرة عبر الرسائل.
Salut depuis chez moi.|Hi from home.|أهلاً من منزلي.
Bonjour depuis le campus.|Hello from campus.|مرحباً من الحرم الجامعي.
Je t'adresse un salut depuis ma ville.|Sending greetings from my city.|أرسل إليك تحية من مدينتي.
Une pensée et un bonjour à distance.|Thinking of you and saying hello from afar.|تحية ودية لك من بعيد.
"""),
]

MEDICATION_BANKS = (
    TEMPLATES["MEDICATION_INFO"],
    triples("""
Quels effets indésirables sont associés à {x} ?|What side effects are associated with {x}?|ما الآثار الجانبية المرتبطة بـ{x}؟
Je cherche à connaître les effets secondaires possibles de {x}.|I'd like to know the possible side effects of {x}.|أود معرفة الآثار الجانبية المحتملة لـ{x}.
Quelles réactions indésirables peuvent survenir avec {x} ?|What adverse reactions may occur with {x}?|ما التفاعلات غير المرغوب فيها التي قد تحدث مع {x}؟
Parle-moi des effets indésirables décrits pour {x}.|Tell me about reported side effects of {x}.|حدثني عن الآثار الجانبية الموصوفة لـ{x}.
"""),
    triples("""
Quelles précautions sont associées à l'utilisation de {x} ?|What precautions are associated with using {x}?|ما الاحتياطات المرتبطة باستعمال {x}؟
Quelles sont les contre-indications de {x} ?|What are the contraindications for {x}?|ما موانع استعمال {x}؟
Je cherche des informations sur les situations où {x} est déconseillé.|I'm looking for information about when {x} is not recommended.|أبحث عن معلومات حول الحالات التي لا يُنصح فيها باستعمال {x}.
Que faut-il savoir sur les précautions d'emploi de {x} ?|What should people know about precautions for {x}?|ما المعلومات المتعلقة باحتياطات استخدام {x}؟
"""),
    triples("""
Existe-t-il des interactions connues avec {x} ?|Are there known interactions with {x}?|هل توجد تداخلات دوائية مع {x}؟
Sous quelles formes ce médicament existe-t-il : {x} ?|What formulations are available for {x}?|ما الأشكال الصيدلانية المتاحة لـ{x}؟
À quelle famille de médicaments appartient {x} ?|What drug class does {x} belong to?|إلى أي فئة دوائية ينتمي {x}؟
Comment agit ce médicament : {x} ?|How does this medication work: {x}?|كيف يعمل هذا الدواء: {x}؟
"""),
)


def normalize_text(text: str, language: str) -> str:
    """Preserve medical meaning; fix contractions and normalize NFC."""
    if language == "fr":
        text = re.sub(r"\bde le\b", "du", text)
        text = re.sub(r"\bà le\b", "au", text)
    if language == "ar":
        text = text.replace("لـال", "لل").replace("بـ", "ب").replace("لـ", "ل")
    return unicodedata.normalize("NFC", " ".join(text.split()))


def chosen_forms(group_index: int, bank: list) -> list:
    # Use a rotating set of four distinct forms across the phrase bank.
    # This is deterministic, with no random or external service dependency.
    return [bank[(group_index + offset) % len(bank)] for offset in (0, 2, 5, 7)]


def concept_variants(intent: str, concept: tuple, index: int) -> list:
    if intent == "MEDICATION_INFO":
        forms = [bank[(index + offset) % len(bank)]
                 for offset, bank in enumerate(MEDICATION_BANKS)]
    elif intent == "EMERGENCY":
        forms = chosen_forms(index, EMERGENCY_FORMS)
    elif intent == "OUT_OF_SCOPE":
        forms = chosen_forms(index, OUTSIDE_FORMS)
    else:
        forms = chosen_forms(index, TEMPLATES[intent])
    output = []
    for form in forms:
        output.append(tuple(template.format(x=value)
                            for template, value in zip(form, concept)))
    return output


def build_rows() -> list[dict[str, str]]:
    rows = []
    for intent in INTENTS:
        if intent == "GREETING":
            groups = GREETINGS
        else:
            concepts = {
                "MEDICATION_INFO": MEDICATIONS,
                "EMERGENCY": EMERGENCIES,
                "OUT_OF_SCOPE": OUTSIDE,
            }.get(intent, TOPICS)
            groups = [concept_variants(intent, concept, index)
                      for index, concept in enumerate(concepts)]

        for group_index, variants in enumerate(groups, 1):
            group_id = f"INT_{intent}_{group_index:03d}"
            for variant_index, phrase in enumerate(variants, 1):
                for language, value in zip(LANGUAGES, phrase):
                    rows.append({
                        "id": f"{group_id}_{variant_index:02d}_{language}",
                        "text": normalize_text(value, language),
                        "language": language,
                        "intent": intent,
                        "group_id": group_id,
                    })

    # Reject exact normalized duplicates, empty fields, or imbalance.
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs")
    seen = set()
    for row in rows:
        if not all(row.values()):
            raise ValueError(f"Empty field: {row['id']}")
        key = (row["language"], row["text"].casefold())
        if key in seen:
            raise ValueError(f"Duplicate text: {row['text']}")
        seen.add(key)
    expected = {(language, intent): 100
                for language in LANGUAGES for intent in INTENTS}
    counts = Counter((row["language"], row["intent"]) for row in rows)
    if counts != expected:
        raise ValueError(f"Unexpected distribution: {counts}")
    return rows


def dataset_bytes(rows: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def generate(output_dir: Path) -> dict:
    rows = build_rows()
    payload = dataset_bytes(rows)
    metadata = {
        "dataset": "ChatBotHealthCare intents",
        "version": "0.1.0-provisional",
        "schema_status": "proposed_pending_nlp_team_agreement",
        "origin": "synthetic_llm_authored_multilingual_phrase_banks_and_templates",
        "human_review": "pending",
        "is_independent_final_test_set": False,
        "rows": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "language_counts": dict(sorted(Counter(row["language"] for row in rows).items())),
        "intent_counts": dict(sorted(Counter(row["intent"] for row in rows).items())),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "grouping": "intent_and_concept_or_greeting_situation; all variants and translations together",
        "limitations": [
            "Synthetic text, not real patient messages or medical advice.",
            "Repeated phrase banks can produce artificial lexical cues and near-duplicates.",
            "Arabic examples use mostly Modern Standard Arabic, not a representative Darija corpus.",
            "Needs fluent-language review, clinical-safety review, and annotation agreement.",
            "A separate held-out, independently authored evaluation set is required.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        output_dir / "intents.csv": payload,
        output_dir / "intents_metadata.json":
            (json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }
    for path, data in paths.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(
                f"Refusing to overwrite different existing file: {path}. "
                "Generate into a separate directory for comparison."
            )
    for path, data in paths.items():
        path.write_bytes(data)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    metadata = generate(args.output_dir)
    print(f"Rows: {metadata['rows']}")
    print(f"Groups: {metadata['groups']}")
    print(f"Languages: {metadata['language_counts']}")
    print(f"Intents: {metadata['intent_counts']}")
    print(f"SHA256: {metadata['sha256']}")
    print("Synthetic provisional dataset; human review pending.")


if __name__ == "__main__":
    main()
