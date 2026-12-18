import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag

lammatizer = WordNetLemmatizer()

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('V'):
        return 'v'
    elif treebank_tag.startswith('J'):
        return 'a'
    elif treebank_tag.startswith('N'):
        return 'n'
    elif treebank_tag.startswith('R'):
        return 'r'
    else:
        return 'n'

text = "the Cats are sleeping on the mat"
tokens = word_tokenize(text)
pos_tags = pos_tag(tokens)
lemmatized_words = []

for word, pos in pos_tags:
    wordnet_pos = get_wordnet_pos(pos)
    lemmatized = lammatizer.lemmatize(word, pos=wordnet_pos)
    lemmatized_words.append(lemmatized)

print("Original text:", text)
print("lemmatized words:", lemmatized_words)
