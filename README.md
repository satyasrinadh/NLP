Natural Language Processing (NLP) Notes 📚
A beginner-friendly GitHub guide to NLP, NLU, NLG, text preprocessing, linguistic analysis, and text vectorization, with examples and practical Python snippets.
📑 Table of Contents
What is NLP?
NLU vs NLG
Tokenization
Stemming
Lemmatization
Named Entity Recognition (NER)
Part-of-Speech (POS) Tagging
Bag of Words (BoW)
TF-IDF
Embeddings
Comparison and Workflow
Try It With Python
References
---
1. What is NLP?
Natural Language Processing (NLP) is a field of artificial intelligence and computer science that helps computers process, analyze, interpret, and generate human language such as text and speech.
Real-world examples: spam detection, machine translation, search, sentiment analysis, speech assistants, summarization, and chatbots.
Input: `I love learning NLP!`
Possible NLP task: sentiment classification
Output: `Positive`
2. NLU vs NLG
Both are areas within the broader field of NLP.
Term	Full form	Main goal	Example
NLP	Natural Language Processing	Process human language	Classify a review
NLU	Natural Language Understanding	Interpret meaning, intent, and context	Understand that "Book a flight" is a booking request
NLG	Natural Language Generation	Produce human-readable or spoken language	Generate "Your flight options are ready"
Remember: NLU focuses on understanding language; NLG focuses on generating language.
3. Tokenization
Tokenization splits text into smaller units called tokens. Tokens may be words, punctuation marks, subwords, or characters, depending on the tokenizer.
Example:
```text
Input:  "I love NLP!"
Output: ["I", "love", "NLP", "!"]
```
Types:
Word tokenization: splits text into words and often punctuation.
Sentence tokenization: splits paragraphs into sentences.
Subword tokenization: splits words into smaller pieces, useful for unfamiliar or rare words.
Use cases: preprocessing, search indexing, and language-model inputs.
4. Stemming
Stemming reduces related word forms to a common stem, often by removing prefixes or suffixes. The output is not guaranteed to be a valid dictionary word.
Example with an English Porter stemmer:
```text
studies  → studi
studying → studi
studied  → studi
```
Pros: fast and simple.  
Cons: may produce unnatural stems or merge words too aggressively.
5. Lemmatization
Lemmatization converts a word to its dictionary/base form, called a lemma. Depending on the approach, it may use the word's grammatical role and context.
```text
running (verb) → run
better  (adjective, comparative) → good
cars    (plural noun) → car
```
Stemming vs Lemmatization
Stemming	Lemmatization
Uses heuristic word reduction	Uses linguistic rules, dictionaries, or models
Can return non-dictionary forms (`studi`)	Aims for valid lemmas (`study`)
Often faster and less context-aware	Can use POS and context for better results
6. Named Entity Recognition (NER)
NER finds mentions of named entities in text and classifies them into categories such as PERSON, ORG, GPE/LOCATION, DATE, and MONEY. Exact labels depend on the model.
```text
Text: "Ada joined Microsoft in Hyderabad on Monday."

Ada       → PERSON
Microsoft → ORG
Hyderabad → GPE (place)
Monday    → DATE
```
Use cases: resume parsing, extracting names from articles, document search, and information extraction.
7. Part-of-Speech (POS) Tagging
POS tagging labels words by their grammatical roles, such as noun, verb, adjective, and adverb. A word's tag can depend on context.
```text
Sentence: "The curious cat sleeps quietly."

The      → DET  (determiner)
curious  → ADJ  (adjective)
cat      → NOUN (noun)
sleeps   → VERB (verb)
quietly  → ADV  (adverb)
.        → PUNCT
```
Use cases: language analysis, syntactic parsing, and text understanding.
8. Bag of Words (BoW)
Bag of Words represents documents as numeric counts of vocabulary terms. It does not preserve word order.
```text
Document 1: "cat likes milk"
Document 2: "cat likes fish"

Vocabulary: [cat, fish, likes, milk]
Document 1: [ 1,    0,    1,    1 ]
Document 2: [ 1,    1,    1,    0 ]
```
Advantages: simple, interpretable, and useful as a baseline.  
Limitations: ignores order and meaning; large vocabularies create sparse vectors.
9. TF-IDF
TF-IDF stands for Term Frequency–Inverse Document Frequency. It scores terms based on how important they are to a document relative to a collection of documents.
TF: frequency of a term within a document.
IDF: discounts terms appearing in many documents.
TF-IDF: combines the two to highlight potentially distinctive terms.
A common conceptual formulation is:
```text
TF-IDF(term, document) = TF(term, document) × IDF(term)
IDF(term) = log(N / df(term))
```
Here `N` is the number of documents and `df(term)` is the number containing the term. Implementations may use smoothing, normalization, or other variants, so their numeric results need not match this simplified formula.
Example: A word such as `algorithm` might receive more weight in a particular technical article than a term that occurs in nearly every document.
Uses: search ranking, keyword extraction, and conventional text classification.
BoW vs TF-IDF
BoW	TF-IDF
Counts term occurrences	Weights term occurrences by corpus-wide rarity
Frequent terms can dominate	Common terms tend to receive reduced weight
Straightforward baseline	Often useful for retrieval and classification
10. Embeddings
Embeddings are learned numerical vector representations of words, subwords, sentences, or documents. Their purpose is to encode some useful properties of language, such as semantic similarity.
```text
"happy"   → [0.12, -0.48, 0.73, ...]
"joyful"  → [0.15, -0.44, 0.70, ...]
```
The numbers above are illustrative only, not actual model outputs.
Common types:
Static word embeddings: Word2Vec, GloVe, FastText. A word generally receives one vector regardless of its sentence context.
Contextual embeddings: transformer-derived representations can vary with surrounding words.
Sentence/document embeddings: represent longer text as one vector for search, similarity, and clustering.
Why embeddings? Unlike plain token-count vectors, many embedding approaches can represent semantic relationships between different words or phrases.
Uses: semantic search, recommendations, clustering, retrieval-augmented generation (RAG), and modern NLP models.
11. Comparison and Workflow
Technique	Output	Main purpose
Tokenization	Tokens	Split text
Stemming	Stems	Heuristic word normalization
Lemmatization	Lemmas	Linguistic base forms
NER	Entity spans + labels	Identify named entities
POS	Token-level grammatical tags	Analyze grammatical roles
BoW	Count vector	Numeric representation
TF-IDF	Weighted sparse vector	Highlight distinctive terms
Embeddings	Dense numerical vectors	Learned semantic representation
Example NLP workflow
```text
Raw text
   ↓
Tokenization / suitable preprocessing
   ↓
Choose a representation: BoW, TF-IDF, or embeddings
   ↓
Train or use a model
   ↓
Task: classification, retrieval, clustering, etc.
```
> **Note:** This is just one possible workflow. NER and POS are often separate tasks, not mandatory stages. Modern transformer models may tokenize and embed text without explicit stemming or lemmatization.
12. Try It With Python
Install the libraries
```bash
pip install nltk spacy scikit-learn
python -m spacy download en_core_web_sm
```
Tokenization, lemmatization, POS, and NER using spaCy
```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Ada is studying NLP at Microsoft in Hyderabad.")

for token in doc:
    print(token.text, "| lemma:", token.lemma_, "| POS:", token.pos_)

for entity in doc.ents:
    print("Entity:", entity.text, "| Label:", entity.label_)
```
> Entity and POS labels are model predictions and may differ from the illustrative examples above.
Stemming using NLTK
```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
for word in ["studies", "studying", "studied"]:
    print(word, "->", stemmer.stem(word))
```
BoW and TF-IDF using scikit-learn
```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

texts = ["cat likes milk", "cat likes fish"]

bow = CountVectorizer()
bow_matrix = bow.fit_transform(texts)
print("BoW vocabulary:", bow.get_feature_names_out())
print("BoW vectors:\n", bow_matrix.toarray())

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(texts)
print("TF-IDF vocabulary:", tfidf.get_feature_names_out())
print("TF-IDF vectors:\n", tfidf_matrix.toarray().round(3))
```
13. References
IBM: NLP vs. NLU vs. NLG
IBM: Named Entity Recognition
spaCy: Linguistic Features
spaCy: Processing Pipelines
scikit-learn: CountVectorizer
scikit-learn: TfidfVectorizer


