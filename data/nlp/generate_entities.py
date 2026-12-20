"""Generate a provisional synthetic medical NER dataset, in FR/EN/AR.

Each annotated surface is inserted explicitly, so offsets reflect the original
generated text. No medical answers, patient data, or external services are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from string import Formatter

LANGUAGES = ("fr", "en", "ar")
LABELS = {"DISEASE", "SYMPTOM", "MEDICATION", "BODY_PART"}
SLOT_LABELS = {"d": "DISEASE", "s": "SYMPTOM", "m": "MEDICATION", "b": "BODY_PART"}


def triples(raw: str) -> list[tuple[str, str, str]]:
    result = []
    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        parts = tuple(unicodedata.normalize("NFC", p.strip())
                      for p in line.split("|"))
        if len(parts) != 3 or not all(parts):
            raise ValueError("Expected three aligned FR | EN | AR texts")
        result.append(parts)
    return result


# A tilde separates a grammatical prefix from the entity surface, for example
# "l'~asthme". Arabic definite articles are part of the annotated surface.
DISEASES = triples("""
l'~asthme|asthma|الربو
le ~diabète de type 2|type 2 diabetes|السكري من النوع الثاني
l'~hypertension artérielle|high blood pressure|ارتفاع ضغط الدم
la ~grippe|influenza|الإنفلونزا
la ~migraine|migraine|الشقيقة
l'~anémie|anemia|فقر الدم
la ~bronchite|bronchitis|التهاب الشعب الهوائية
la ~pneumonie|pneumonia|الالتهاب الرئوي
la ~gastro-entérite|gastroenteritis|التهاب المعدة والأمعاء
l'~eczéma|eczema|الأكزيما
l'~arthrose|osteoarthritis|الفصال العظمي
la ~rhinite allergique|allergic rhinitis|التهاب الأنف التحسسي
l'~hépatite B|hepatitis B|التهاب الكبد ب
la ~tuberculose|tuberculosis|السل
l'~ostéoporose|osteoporosis|هشاشة العظام
la ~conjonctivite|conjunctivitis|التهاب الملتحمة
la ~sinusite|sinusitis|التهاب الجيوب الأنفية
l'~otite|an ~ear infection|التهاب الأذن
l'~insomnie|insomnia|الأرق
l'~infection urinaire|a ~urinary tract infection|التهاب المسالك البولية
""")
MEDICATIONS = triples("""
le ~paracétamol|paracetamol|الباراسيتامول
l'~ibuprofène|ibuprofen|الإيبوبروفين
l'~amoxicilline|amoxicillin|الأموكسيسيلين
la ~metformine|metformin|الميتفورمين
le ~salbutamol|salbutamol|السالبوتامول
l'~oméprazole|omeprazole|الأوميبرازول
la ~cétirizine|cetirizine|السيتيريزين
la ~loratadine|loratadine|اللوراتادين
l'~insuline|insulin|الأنسولين
l'~amlodipine|amlodipine|الأملوديبين
le ~losartan|losartan|اللوسارتان
l'~atorvastatine|atorvastatin|الأتورفاستاتين
la ~lévothyroxine|levothyroxine|الليفوثيروكسين
l'~azithromycine|azithromycin|الأزيثروميسين
le ~pantoprazole|pantoprazole|البانتوبرازول
la ~prednisone|prednisone|البريدنيزون
le ~métronidazole|metronidazole|الميترونيدازول
le ~bisoprolol|bisoprolol|البيسوبرولول
la ~doxycycline|doxycycline|الدوكسيسيكلين
le ~clotrimazole|clotrimazole|الكلوتريمازول
""")
# Symptom phrases are specific to the surface. The prefix (e.g. une, a)
# is real text but excluded from the annotation.
SYMPTOMS = triples("""
une ~toux|a ~cough|السعال
une ~fièvre|a ~fever|الحمى
un ~mal de tête|a ~headache|الصداع
des ~nausées|nausea|الغثيان
une ~fatigue|fatigue|التعب
un ~essoufflement|shortness of breath|ضيق التنفس
des ~démangeaisons|itching|الحكة
une ~douleur|pain|الألم
une ~rougeur|redness|الاحمرار
des ~éternuements|sneezing|العطاس
un ~gonflement|swelling|التورم
des ~vertiges|dizziness|الدوار
une ~diarrhée|diarrhea|الإسهال
des ~vomissements|vomiting|القيء
une ~raideur|stiffness|التيبس
une ~sécheresse|dryness|الجفاف
une ~irritation|irritation|التهيج
une ~sensation de brûlure|a ~burning sensation|الإحساس بالحرقان
des ~crampes|cramps|التقلصات
une ~sensibilité douloureuse|tenderness|الإيلام
""")
BODIES = triples("""
du ~genou|my ~knee|الركبة
de la ~cheville|my ~ankle|الكاحل
du ~poignet|my ~wrist|المعصم
du ~coude|my ~elbow|المرفق
de l'~épaule|my ~shoulder|الكتف
du ~dos|my ~back|الظهر
de la ~gorge|my ~throat|الحلق
de l'~œil|my ~eye|العين
de l'~oreille|my ~ear|الأذن
du ~pied|my ~foot|القدم
de la ~main|my ~hand|اليد
de la ~nuque|my ~neck|مؤخرة العنق
du ~ventre|my ~abdomen|البطن
du ~mollet|my ~calf|ربلة الساق
du ~visage|my ~face|الوجه
du ~bras|my ~arm|الذراع
de la ~jambe|my ~leg|الساق
de la ~lèvre|my ~lip|الشفة
de la ~hanche|my ~hip|الورك
de la ~cuisse|my ~thigh|الفخذ
""")
BANKS = {
    "DISEASE": triples("""
J'aimerais en savoir plus sur {d}.|I'd like to learn more about {d}.|أود أن أعرف المزيد عن {d}.
Peux-tu expliquer ce qu'est {d} ?|Can you explain what {d} is?|هل يمكنك شرح ما هو {d}؟
Le document que je consulte ne mentionne pas {d}.|The document I'm reading does not mention {d}.|الوثيقة التي أقرأها لا تذكر {d}.
Le terme {d} m'intrigue : quelle est sa signification ?|I came across {d}: what does it mean?|قرأت عن {d}، ما المقصود به؟
Je ne pense pas avoir {d}.|I don't think I have {d}.|لا أعتقد أنني مصاب بمرض {d}.
J'ai entendu parler de ce sujet : {d}.|I've heard about this condition: {d}.|سمعت عن هذه الحالة: {d}.
Je lis des informations sur {d}, mais j'ai encore des questions.|I'm reading about {d}, but I still have questions.|أقرأ معلومات عن {d} ولا تزال لدي أسئلة.
Un document mentionne {d} ; peux-tu m'en dire plus ?|I see {d} mentioned in a document; can you tell me more?|ورد ذكر {d} في وثيقة، هل يمكنك توضيح الأمر؟
Je cherche à comprendre {d} et je voudrais une définition simple.|I'm trying to understand {d} and would like a simple definition.|أحاول فهم {d} وأريد تعريفاً بسيطاً.
J'ai lu un texte sur {d}. Je ne comprends toujours pas ce qu'est {d}.|I read about {d}. I still don't understand what {d} is.|قرأت عن {d}، لكنني لا أفهم معنى {d} حتى الآن.
"""),
    "MEDICATION": triples("""
À quoi sert {m} ?|What is {m} used for?|ما استخدامات {m}؟
J'ai une question sur {m}.|I have a question about {m}.|لدي سؤال عن {m}.
Je ne prends pas {m}.|I'm not taking {m}.|أنا لا أتناول {m}.
Peux-tu me renseigner sur {m} ?|Can you tell me about {m}?|هل يمكنك إعطائي معلومات عن {m}؟
Je cherche une notice concernant {m}.|I'm looking for information about {m}.|أبحث عن نشرة معلومات حول {m}.
Quels effets indésirables sont décrits pour {m} ?|What side effects are reported for {m}?|ما الآثار الجانبية الموصوفة لهذا الدواء: {m}؟
Quelqu'un m'a parlé de ce médicament : {m}.|Someone mentioned this medication: {m}.|حدثني أحدهم عن هذا الدواء: {m}.
Je voudrais connaître les précautions liées à ce médicament : {m}.|I'd like to know about precautions for {m}.|أود معرفة احتياطات استعمال {m}.
Je lis une fiche qui cite {m}, sans intention de le prendre.|I'm reading a leaflet mentioning {m}, without intending to take it.|أقرأ نشرة تذكر {m} دون أن أنوي تناوله.
J'ai lu le nom {m} deux fois et je voudrais comprendre à quoi sert {m}.|I saw the name {m} twice and want to understand what {m} is used for.|قرأت اسم {m} مرتين وأريد فهم استخدامات {m}.
"""),
    "SYMPTOM_BODY": triples("""
Je ressens {s} au niveau {b}.|I am experiencing {s} in {b}.|أشعر ب{s} في {b}.
Au niveau {b}, je remarque {s}.|In {b}, I've noticed {s}.|في {b} ألاحظ {s}.
Je ne ressens plus ce symptôme : {s}, au niveau {b}.|I no longer experience this symptom in {b}: {s}.|لم أعد أشعر بهذا العرض في {b}: {s}.
Ma question concerne {s} au niveau {b}.|My question is about {s} in {b}.|سؤالي يتعلق ب{s} في {b}.
J'ai noté {s} au niveau {b} dans mon journal.|I noted {s} in {b} in my journal.|دوّنت حدوث {s} في {b} في مذكرتي.
Je cherche des informations sur {s} au niveau {b}.|I'm looking for information about {s} in {b}.|أبحث عن معلومات عن {s} في {b}.
Je voudrais décrire {s} au niveau {b}.|I'd like to describe {s} that I experience in {b}.|أود وصف {s} التي أشعر بها في {b}.
Je remarque depuis peu {s} au niveau {b}.|I've recently noticed {s} in {b}.|لاحظت مؤخراً {s} في {b}.
Puis-je poser une question sur {s} au niveau {b} ?|Can I ask about {s} that I feel in {b}?|هل يمكنني طرح سؤال حول {s} في {b}؟
J'ai déjà ressenti {s} au niveau {b} ; maintenant je note de nouveau {s}.|I've had {s} in {b} before; now I notice {s} again.|شعرت سابقاً ب{s} في {b}، وألاحظ الآن {s} من جديد.
"""),
    "DISEASE_SYMPTOM": triples("""
Peut-on observer {s} chez une personne ayant {d} ?|Could someone with {d} experience {s}?|هل يمكن أن يشعر المصاب ب{d} ب{s}؟
Je cherche des informations sur {d} et {s}.|I'm looking for information about {d} and {s}.|أبحث عن معلومات حول {d} و{s}.
Je n'ai pas de diagnostic confirmé pour {d}, mais je voudrais discuter du symptôme suivant : {s}.|I don't have a confirmed diagnosis of {d}, but I'd like to discuss {s}.|لم يتم تأكيد إصابتي بهذا المرض: {d}، لكنني أود مناقشة {s}.
Est-ce que {s} peut faire partie des manifestations de cette maladie : {d} ?|Can {s} be a symptom of {d}?|هل يمكن أن يكون {s} من أعراض {d}؟
Je voudrais savoir quel lien éventuel existe entre {d} et {s}.|I'd like to understand whether there is a link between {d} and {s}.|أود أن أعرف ما إذا كانت هناك علاقة بين {d} و{s}.
Ma question concerne {d}, notamment le symptôme suivant : {s}.|My question is about {d}, especially this symptom: {s}.|سؤالي يتعلق ب{d} وخاصة العرض التالي: {s}.
Je ne ressens pas ce symptôme : {s}. Je lis au sujet de cette maladie : {d}.|I don't have this symptom: {s}. I'm reading about {d}.|لا أعاني من العرض التالي: {s}. أقرأ عن مرض {d}.
Les documents sur {d} peuvent-ils mentionner {s} ?|Could documents about {d} mention {s}?|هل يمكن أن تذكر الوثائق حول {d} العرض التالي: {s}؟
Je voudrais comprendre {s} sans supposer qu'il s'agit de cette maladie : {d}.|I want to understand {s} without assuming it's {d}.|أريد أن أفهم {s} دون افتراض الإصابة ب{d}.
Dans mes lectures sur {d}, je rencontre le terme {s}. Quel rapport éventuel avec {d} ?|While reading about {d}, I saw {s}. Could it be related to {d}?|أثناء القراءة عن {d} وجدت ذكر {s}. هل هناك علاقة محتملة مع {d}؟
"""),
    "MEDICATION_SYMPTOM": triples("""
J'ai une question sur {m} et {s}.|I have a question about {m} and {s}.|لدي سؤال حول {m} و{s}.
Peut-il exister un lien entre {m} et {s} ?|Could there be a link between {m} and {s}?|هل يمكن أن توجد علاقة بين {m} و{s}؟
Je ne prends pas {m}, mais je voudrais comprendre {s}.|I'm not taking {m}, but I'd like to understand {s}.|لا أتناول {m}، لكنني أود فهم {s}.
Le médicament que je recherche est {m}. Le symptôme qui m'intéresse est {s}.|The medication I'm researching is {m}. The symptom I'm interested in is {s}.|أبحث عن الدواء التالي: {m}. والعرض الذي يهمني هو {s}.
Je voudrais lire des informations générales concernant {m} et {s}.|I'd like to read general information about {m} and {s}.|أود قراءة معلومات عامة عن {m} و{s}.
{m} : je voudrais savoir si la notice évoque {s}.|{m}: I'd like to know whether the leaflet mentions {s}.|{m}: أود معرفة ما إذا كانت النشرة تذكر {s}.
Je ne ressens pas ce symptôme : {s}. Je me renseigne sur {m}.|I don't have this symptom: {s}. I'm asking about {m}.|لا أعاني من العرض التالي: {s}. أستفسر عن {m}.
Je lis une discussion dans laquelle on mentionne {m} ainsi que {s}.|I'm reading a discussion that mentions {m} and {s}.|أقرأ نقاشاً ورد فيه ذكر {m} و{s}.
Est-ce que les informations sur {m} parlent aussi de ce symptôme : {s} ?|Does the information about {m} also discuss this symptom: {s}?|هل تتناول المعلومات حول {m} العرض التالي: {s}؟
Je cherche {m} dans une fiche. Je voudrais comprendre ce que cette fiche dit sur {s} et {m}.|I'm looking up {m} in a leaflet. I'd like to understand what it says about {s} and {m}.|أبحث عن {m} في نشرة، وأريد فهم ما تقوله عن {s} و{m}.
"""),
}

# Twenty varied symptom/body scenarios, followed by fifteen disease/symptom
# and fifteen medication/symptom scenarios. Pairings are fictional questions,
# not assertions of diagnosis, causality or indications.
BODY_SYMPTOM = (7, 10, 7, 8, 14, 7, 16, 8, 7, 17,
                6, 14, 18, 18, 8, 7, 10, 15, 7, 18)
DISEASE_SYMPTOM = (0, 4, 2, 1, 3, 4, 0, 5, 12, 6, 14, 9, 3, 0, 7)
MEDICATION_SYMPTOM = (1, 2, 8, 12, 0, 3, 4, 9, 11, 10, 2, 7, 4, 13, 3)

# Ten no-entity conversation groups, five variants per language.
EMPTY_GROUPS = [
    triples("""
Bonjour, comment vas-tu ?|Hello, how are you?|مرحبا، كيف حالك؟
Salut, comment ça va aujourd'hui ?|Hi, how's it going today?|أهلاً، كيف الأمور اليوم؟
Bonjour, j'espère que tu vas bien.|Hello, I hope you're doing well.|مرحباً، أتمنى أن تكون بخير.
Coucou, quoi de neuf ?|Hey, what's new?|أهلاً، ما الجديد؟
Salut, tout va bien de ton côté ?|Hi, is everything going well?|أهلاً، هل الأمور بخير عندك؟
"""),
    triples("""
Merci pour ton aide.|Thank you for your help.|شكراً على مساعدتك.
Je te remercie pour tes explications.|Thanks for your explanations.|أشكرك على توضيحاتك.
C'est gentil de m'avoir aidé.|It was kind of you to help me.|من لطفك أن تساعدني.
Merci beaucoup pour ta réponse.|Many thanks for your reply.|شكراً جزيلاً على ردك.
J'apprécie ton assistance.|I appreciate your assistance.|أقدر مساعدتك.
"""),
    triples("""
Peux-tu expliquer cela plus simplement ?|Can you explain that more simply?|هل يمكنك شرح ذلك ببساطة أكثر؟
Je n'ai pas bien compris ce que tu as dit.|I didn't quite understand what you said.|لم أفهم جيداً ما قلته.
Pourrais-tu reformuler ta réponse ?|Could you rephrase your answer?|هل يمكنك إعادة صياغة إجابتك؟
J'aurais besoin d'une explication plus claire.|I'd need a clearer explanation.|أحتاج إلى شرح أوضح.
Fais un résumé en quelques mots.|Summarize it in a few words.|لخص ذلك في كلمات قليلة.
"""),
    triples("""
Quelles sont tes sources ?|What are your sources?|ما مصادرك؟
Où trouver le document que tu cites ?|Where can I find the document you cite?|أين أجد الوثيقة التي تستشهد بها؟
Peux-tu préciser la provenance de cette information ?|Can you clarify where this information comes from?|هل يمكنك توضيح مصدر هذه المعلومات؟
As-tu un lien vers la publication ?|Do you have a link to the publication?|هل لديك رابط للمنشور؟
Comment vérifier cette référence ?|How can I check this reference?|كيف يمكنني التحقق من هذا المرجع؟
"""),
    triples("""
Réponds-moi en français, s'il te plaît.|Please answer me in French.|أجبني بالفرنسية من فضلك.
Peux-tu utiliser la langue française ?|Could you use the French language?|هل يمكنك استخدام اللغة الفرنسية؟
Je préfère lire la réponse en français.|I'd prefer to read the response in French.|أفضل قراءة الإجابة باللغة الفرنسية.
Présente cette information en français.|Present this information in French.|اعرض هذه المعلومات بالفرنسية.
Traduis ta réponse en français.|Translate your answer into French.|ترجم إجابتك إلى الفرنسية.
"""),
    triples("""
Au revoir, à bientôt !|Goodbye, see you soon!|وداعاً، إلى اللقاء!
Je dois partir, à la prochaine.|I have to go, see you next time.|علي أن أذهب، إلى المرة القادمة.
Bonne journée, on se retrouve plus tard.|Have a good day, talk to you later.|أتمنى لك يوماً سعيداً، نتحدث لاحقاً.
Je termine notre discussion pour aujourd'hui.|I'm ending our conversation for today.|سأنهي محادثتنا لهذا اليوم.
À plus tard et merci encore.|See you later and thanks again.|إلى اللقاء وشكراً مرة أخرى.
"""),
    triples("""
Est-ce que tu conserves mes conversations ?|Do you keep my conversations?|هل تحتفظ بمحادثاتي؟
Comment sont protégées les informations que je saisis ?|How is the information I enter protected?|كيف تتم حماية المعلومات التي أدخلها؟
Je voudrais comprendre tes règles de confidentialité.|I'd like to understand your privacy rules.|أود فهم قواعد الخصوصية لديك.
Mes messages sont-ils enregistrés ?|Are my messages stored?|هل يتم تخزين رسائلي؟
Qui peut lire le contenu que je t'envoie ?|Who can read the content I send you?|من يمكنه قراءة المحتوى الذي أرسله إليك؟
"""),
    triples("""
Peux-tu me dire la capitale du Canada ?|Can you tell me the capital of Canada?|هل يمكنك إخباري بعاصمة كندا؟
Quelle ville est la capitale canadienne ?|Which city is the Canadian capital?|ما المدينة التي تعد عاصمة كندا؟
Je cherche le nom de la capitale du Canada.|I'm looking for the name of Canada's capital.|أبحث عن اسم عاصمة كندا.
Connais-tu la capitale du Canada ?|Do you know Canada's capital?|هل تعرف عاصمة كندا؟
Rappelle-moi quelle est la capitale du Canada.|Remind me what Canada's capital is.|ذكرني بعاصمة كندا.
"""),
    triples("""
Comment apprendre la programmation en Python ?|How can I learn Python programming?|كيف أتعلم البرمجة بلغة بايثون؟
Je cherche un cours pour débuter en Python.|I'm looking for a beginner Python course.|أبحث عن دورة بايثون للمبتدئين.
Par où commencer pour étudier Python ?|Where should I start learning Python?|من أين أبدأ تعلم بايثون؟
Connais-tu des exercices simples de Python ?|Do you know any simple Python exercises?|هل تعرف تمارين بسيطة في بايثون؟
J'aimerais progresser en programmation Python.|I'd like to improve my Python programming.|أود تطوير مهاراتي في البرمجة بلغة بايثون.
"""),
    triples("""
Peux-tu m'aider à préparer un rendez-vous ?|Can you help me prepare for an appointment?|هل يمكنك مساعدتي في التحضير لموعد؟
Je voudrais organiser les questions à poser lors de mon rendez-vous.|I'd like to organize the questions to ask at my appointment.|أود تنظيم الأسئلة التي سأطرحها خلال موعدي.
Que puis-je noter avant une consultation ?|What could I write down before an appointment?|ما الذي يمكنني تدوينه قبل الموعد؟
J'aimerais préparer une liste de sujets à aborder.|I'd like to prepare a list of topics to discuss.|أود إعداد قائمة بالمواضيع التي سأناقشها.
Comment préparer mes notes pour la consultation ?|How can I prepare my notes for the appointment?|كيف أجهز ملاحظاتي للموعد؟
"""),
]


def render(template: str, slots: dict[str, str], language: str) -> tuple[str, list[dict]]:
    """Render text and compute code-point spans as each annotated slot is added."""
    chunks = []
    entities = []
    offset = 0
    for literal, field, spec, conversion in Formatter().parse(template):
        chunks.append(literal)
        offset += len(literal)
        if field is None:
            continue
        if spec or conversion:
            raise ValueError("Formatting modifiers are not supported")
        value = slots[field]
        prefix, sep, entity = value.partition("~")
        if not sep:
            prefix, entity = "", prefix
        start = offset + len(prefix)
        end = start + len(entity)
        chunks.extend((prefix, entity))
        entities.append({"text": entity, "label": SLOT_LABELS[field],
                         "start": start, "end": end})
        offset = end
    text = "".join(chunks)

    # Never normalize or edit the text after computing offsets.
    if text != unicodedata.normalize("NFC", text):
        raise ValueError("Non-NFC text; normalize inputs before calculating offsets")
    for entity in entities:
        if text[entity["start"]:entity["end"]] != entity["text"]:
            raise ValueError("Invalid entity offset")
    return text, entities


def group_specs():
    for i, d in enumerate(DISEASES, start=1):
        yield "DISEASE", i, {"d": d}
    for i, m in enumerate(MEDICATIONS, start=1):
        yield "MEDICATION", i, {"m": m}
    for i, (b, symptom_index) in enumerate(zip(BODIES, BODY_SYMPTOM), start=1):
        yield "SYMPTOM_BODY", i, {"s": SYMPTOMS[symptom_index], "b": b}
    for i, symptom_index in enumerate(DISEASE_SYMPTOM, start=1):
        yield "DISEASE_SYMPTOM", i, {"d": DISEASES[i - 1], "s": SYMPTOMS[symptom_index]}
    for i, symptom_index in enumerate(MEDICATION_SYMPTOM, start=1):
        yield "MEDICATION_SYMPTOM", i, {"m": MEDICATIONS[i - 1], "s": SYMPTOMS[symptom_index]}


def build_rows() -> list[dict]:
    rows = []
    for category, index, values in group_specs():
        group_id = f"NER_{category}_{index:03d}"
        bank = BANKS[category]
        variants = [(index - 1 + offset) % len(bank) for offset in (0, 2, 4, 7, 9)]
        for variant_number, template_index in enumerate(variants, start=1):
            for language_index, language in enumerate(LANGUAGES):
                slots = {key: value[language_index] for key, value in values.items()}
                template = bank[template_index][language_index]
                text, entities = render(template, slots, language)
                rows.append({"id": f"{group_id}_{variant_number:02}_{language}",
                             "text": text, "language": language,
                             "group_id": group_id, "entities": entities})

    for index, phrases in enumerate(EMPTY_GROUPS, start=1):
        group_id = f"NER_EMPTY_{index:03d}"
        for variant_number, phrase in enumerate(phrases, start=1):
            for language, text in zip(LANGUAGES, phrase):
                rows.append({"id": f"{group_id}_{variant_number:02}_{language}",
                             "text": text, "language": language,
                             "group_id": group_id, "entities": []})

    if len(rows) != 1500:
        raise ValueError(f"Expected 1500 rows, got {len(rows)}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    if len({(row["language"], row["text"].casefold()) for row in rows}) != len(rows):
        raise ValueError("Duplicate normalized text")
    if Counter(row["language"] for row in rows) != {lang: 500 for lang in LANGUAGES}:
        raise ValueError("Language imbalance")
    return rows


def generate(output_dir: Path) -> dict:
    rows = build_rows()
    payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")

    metadata = {
        "dataset": "ChatBotHealthCare medical NER",
        "version": "0.1.0-provisional",
        "schema_status": "proposed_pending_nlp_team_agreement",
        "origin": "synthetic_llm_authored_multilingual_phrase_banks_and_annotated_slots",
        "human_review": "pending",
        "is_independent_final_test_set": False,
        "rows": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "languages": dict(sorted(Counter(row["language"] for row in rows).items())),
        "entities": dict(sorted(Counter(e["label"] for r in rows for e in r["entities"]).items())),
        "entity_count": sum(len(r["entities"]) for r in rows),
        "empty_entity_examples": sum(not r["entities"] for r in rows),
        "offset_convention": "zero-based Python Unicode code points, end-exclusive, original text is NFC",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "limitations": [
            "All examples are fictional and not human-reviewed.",
            "Template-based synthetic data may contain awkward or repetitive formulations.",
            "Entity types and Arabic boundary conventions are provisional.",
            "Arabic is primarily Modern Standard Arabic, not a representative Darija dataset.",
            "Independent human-authored validation and test data are required.",
        ],
    }
    files = {
        "entities.jsonl": payload,
        "entities_metadata.json":
            (json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        p = output_dir / name
        if p.exists() and p.read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite different file: {p}")
    for name, content in files.items():
        (output_dir / name).write_bytes(content)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    meta = generate(args.output_dir)
    print("Rows:", meta["rows"])
    print("Groups:", meta["groups"])
    print("Languages:", meta["languages"])
    print("Entity labels:", meta["entities"])
    print("Total entities:", meta["entity_count"])
    print("Empty entity examples:", meta["empty_entity_examples"])
    print("SHA256:", meta["sha256"])
    print("Synthetic provisional dataset; human review pending.")


if __name__ == "__main__":
    main()
