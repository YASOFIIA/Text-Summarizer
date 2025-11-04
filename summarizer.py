from transformers import BartTokenizer, BartForConditionalGeneration
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords

nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def transformer_summarize(text):
    tokenizer = BartTokenizer.from_pretrained('facebook/bart-base')
    model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')
    # function for blocks
    def summarize_block(text_block,max_input_tokens=1024):
        inputs = tokenizer.encode(text_block, return_tensors='pt', max_length=max_input_tokens, truncation=True)
        summary_ids = model.generate(inputs, max_length=130,min_length=30, length_penalty=4.0, num_beams=2, early_stopping=True)
        return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


    # split the text into paragraphs
    sentences = sent_tokenize(text)
    blocks = []
    block = ""
    token_count = 0

    for sent in sentences:
        tokens = tokenizer.encode(sent, add_special_tokens=False)
        if token_count + len(tokens) < 900:
            block += " " + sent
            token_count += len(tokens)
        else:
            blocks.append(block.strip())
            block = sent
            token_count = len(tokens)

    if block:
        blocks.append(block.strip())

    # creating summary
    summaries = []
    for i, b in enumerate(blocks):
        summaries.append(summarize_block(b))

    final_summary = " ".join(summaries)
    return final_summary


def simple_summarize(text):
    # split the text into sentences
    sentences = sent_tokenize(text)
    # sentences preprocessing
    def preprocess(sentence):
        tokens= word_tokenize(sentence.lower())
        return ' '.join([word for word in tokens if word not in stop_words and len(word) > 2])
    cleaned_sentences = [preprocess(sent) for sent in sentences]

    if not any(cleaned_sentences):
        return "The text could not be summarized because it contains no meaningful words after preprocessing."
    # TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(cleaned_sentences)
    tfidf_scores = tfidf_matrix.toarray()
    # score for every sentences
    sentence_score = []

    for idx, sent in enumerate(sentences):
        tfidf_score = sum(tfidf_scores[idx])
        length_penalty = 1 / (len(sent.split()) + 1)
        position_weights = 1 if idx == 0 or idx == len(sentences) - 1 else 0.8
        score =tfidf_score * length_penalty * position_weights
        sentence_score.append((sent, score))


    n = 7
    top_sentences = sorted(sentence_score, key=lambda x: x[1], reverse=True) [:n]
    summary = ' '.join([s[0] for s in top_sentences])
    return summary
