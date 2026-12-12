import re
from pathlib import Path

# declare all the variable
#  
# HTML tags
HTML_RE = re.compile(r'<[^>]+>')              

# links
URL_RE = re.compile(r'(https?://\S+|www\.\S+)')    

# email
EMAIL_RE = re.compile(r'\S+@\S+')                             

# add diacritcs
DIACRITICS_RE = re.compile(r'[\u0617-\u061A\u064B-\u0652\u0670]')  

# elongation
TATWEEL = '\u0640'                                   

# non-arabic
NON_ARABIC_RE = re.compile(r'[^\u0621-\u064A\s]')             


# normalizing the words
def normalize_arabic(text):
    text = re.sub('[إأآٱ]' , 'ا' , text)
    text = text.replace('ى' , 'ي')
    text = text.replace('ة' , 'ه')
    return text

# load stopwords and normalize it
def load_stopwords():
    path = Path(__file__).with_name('arabic_stopwords.txt')
    words = path.read_text(encoding='utf-8').split()
    return {normalize_arabic(DIACRITICS_RE.sub('', w)) for w in words}

# load the stopwords with normalizing
ARABIC_STOPWORDS = load_stopwords()


def clean_text(text) :
    # lowercase
    text = str(text).lower()     
    # HTML tags            
    text = HTML_RE.sub(' ', text)       
    # URL and links     
    text = URL_RE.sub(' ', text)       
    # emails      
    text = EMAIL_RE.sub(' ', text)     
    # diacritcs    
    text = DIACRITICS_RE.sub('', text)  
    # elongation
    text = text.replace(TATWEEL, '')       
    # normalizing  
    text = normalize_arabic(text)      
    # non arabic      
    text = NON_ARABIC_RE.sub(' ', text)  
    # delete the one charcter and all stopwords
    tokens = text.split()
    tokens = [a for a in tokens if len(a) > 1 and a not in ARABIC_STOPWORDS]
    return ' '.join(tokens)


# apply the function in all data
def clean_texts(texts):
    return [clean_text(t) for t in texts]
