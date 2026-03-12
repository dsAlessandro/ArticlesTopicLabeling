from sklearn.ensemble import RandomForestClassifier

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import numpy as np
from datetime import datetime



# Global variables
title_words = []
overall_title_words = []
documents_in_type = []
title_encountered_words = set()

article_words = []
overall_article_words = []
article_encountered_words = set()
article_threshold = 20
title_threshold = 5
words_src = []





def plain_text(article):
    article = article.replace("\\", "")
    
    article = article.replace("\'s", "")
    article = article.replace("\'re", "")
    article = article.replace("\'t", "")
    
    new_string = ""

    open = False

    #Retrieveing plain text not wrapped in triangular parenthesis
    for char in article:
        if char == '<':
            new_string = new_string + " "
            open = True
        
        elif char == '>' and open:
            new_string = new_string + " "
            open = False
        
        #unknown character, simply put space
        elif not (65 <= ord(char) <= 90 or 97 <= ord(char) <= 122):
            new_string = new_string + " "
        
        #known character, not in a triangular parenthesis
        elif (65 <= ord(char) <= 90 or 97 <= ord(char) <= 122) and not open:
            new_string = new_string + char.lower()

        #known character, in a parenthesis
        else:
            pass
    
    fields = new_string.split(" ")
    new_article = [w for w in fields if w != ""]
    
    plain_text = " ".join(new_article)
    return plain_text



def article_preprocessor(article):
    if not isinstance(article, str):
        print(f"article {article} is not a string!")
        return article
    
    
    #Retrieving images descriptions
    img_fields = article.split('alt=')

    alts_words = []
    n = len(img_fields)
    if (n >= 2):
        for i in range(1, n):
            text_fields = img_fields[i].split("\"")
        
            img_text = plain_text(text_fields[0])
            alts_words.append(img_text)
        #print(img_text)
    
    else:
        img_text = ""
        
        
        
    #Retrieving links fields
    link_fields = article.split('href=')

    link_words = []
    
    n = len(link_fields)
    if (n >= 2):
        for i in range(1, n):
            text_fields = link_fields[i].split(">")
            domains = text_fields[0].split("/")
            for domain in domains:
                pt = plain_text(domain)
                if pt != "" and pt != " ":
                    link_words.append(pt)
            # img_text = plain_text(text_fields[1])
            #print(img_text)
    
    else:
        text_fields = ""
        
        
    #Retrieving imgs srcs
    src_fields = article.split('src=')

    src_words = []
    
    n = len(src_fields)
    if (n >= 2):
        for i in range(1, n):
            text_fields = src_fields[i].split(">")
            domains = text_fields[0].split("/")
            for domain in domains:
                pt = plain_text(domain)
                if pt != "" and pt != " ":
                    src_words.append(pt)
            # img_text = plain_text(text_fields[1])
            #print(img_text)
    
    else:
        text_fields = ""
    
    
    
    article_text = plain_text(article)
    
    full_text = article_text + " " + " ".join(alts_words) + " " + " ".join(link_words) + " " + " ".join(src_words)

    return full_text.strip()


def remove_stopwords(article):
    try:
        fields = article.split()
    except Exception:
        print(f"article ->{article}<- seems to not work")
        return ""
    
    stop_words = ENGLISH_STOP_WORDS
    
    new_words = [w for w in fields if (w not in stop_words and len(w) > 1)]
    
    return " ".join(new_words)




def extract_page_rank_info(num):
    l = []
    l.append(num)
    l.append(num/5) #min-max scaling
    
    #introduco un field booleano che vale 1 se il page_rank è 5
    if (num == 5):
        l.append(1)
    else:
        l.append(0)
    
    return np.array(l)





def extract_day_of_the_year(text):
    
    #text is in format "yyyy-mm-dd"
    s = text[5:10]

    # che giorno dell'anno è
    l = []
    
    #wether it has timestamp or not
    if (text == "0000-00-00 00:00:00"):
        l.append(0)
    else:
        l.append(1)
    
    day_of_the_year = 0
    
    if s == "00-00":
            day_of_the_year = 0
            day_of_the_week = 0
    
    else:
        date = datetime.strptime(text[0:10], "%Y-%m-%d")
        day_of_the_week = date.isoweekday()
        
        
        date = datetime.strptime(s, "%m-%d")
        day_of_year = date.timetuple().tm_yday
        day_of_the_year = day_of_year
        
    
    
    
    # anno (numero)
    year = int(text[0:4])
    
    
    # mese (numero)
    month = int(text[5:7])
    
    # giorno (numero)
    day = int(text[8:10])
    

    hour = int(text[11:13])
    
    
    l.append(year)
    
    l.append(month)
    
    l.append(day) #tra 1 e 31
    
    l.append(day_of_the_year) # tra 1 e 365
    
    #l.append(day_of_the_week) #tra 1 e 7
    
    l.append(hour)
    
    
    l.append(np.sin((month/12) * 2 * np.pi))
    
    l.append(np.sin((day/31) * 2 * np.pi))
    
    l.append(np.sin((day_of_the_year/12) * 2 * np.pi))
    
    l.append((np.sin(hour) / 24) * 2 * np.pi)
    
    
    l.append(np.cos((month/12) * 2 * np.pi))
    
    l.append(np.cos((day/31) * 2 * np.pi))
    
    l.append(np.cos((day_of_the_year/12) * 2 * np.pi))
    
    l.append((np.cos(hour) / 24) * 2 * np.pi)
    
    return np.array(l)



#find in how many documents of a certain kind a word has appeared
def find_document_frequency_in_type_title(text, index):
    
    documents_in_type[index] += 1
    
    diz_appeared = {}
    fields = text.split()
    for w in fields:
        title_encountered_words.add(w)
    
        #se in questo titolo non avevo ancora mai visto questa parola
        if (not (w in diz_appeared.keys())):
            #segno che adesso l'ho incontrata, e la prossima volta la skippo
            diz_appeared[w] = 1

            #aumento di 1 il numero di volte che l'ho incontrata in documenti di questo tipo
            #.get(w, 0) ritorna 0 se quella chiave non esisteva, altrimenti ritorna il valore associatogli
            title_words[index][w] = title_words[index].get(w, 0) + 1

        overall_title_words[index][w] = overall_title_words[index].get(w, 0) + 1
                
             

#produce all dbg files
def fill_dict_title(df, index):

    #tieni solo i documenti relativi al label attuale, index è una variabile globale settata dalla pipeline
    mask = (df['label'] == index)
    df = df.loc[mask]
        
        
    df = df.drop('label', axis = 1)

    df["title"] = df["title"].apply(article_preprocessor) #normalizza la capitalization, rimuove simboli
    df["title"] = df["title"].apply(remove_stopwords) #rimuove le stopwords
    df["title"].apply(find_document_frequency_in_type_title, index = index)
    
    
    
def vectorize_title(text):
    
    #qualora la stringa sia vuota non posso estrarre alcuna feature e quindi ritorno un array
    #di 17 elementi nulli perché in generale estraggo 17 feature da un titolo
    n_features = 17
    if (text == ""):
        return np.zeros(n_features)
    
    
    
    l = []
    p = 0.0
    alpha = 1
    
    for i in range(7):
        l.append(0)
        


    fields = text.split(" ")
    
    for w in fields:
        
        #per ogni parola del titolo, valuto quanto è 'associata' probabilisticamente parlando ad un label
        for label in range(7):
            count = title_words[label].get(w, 0) #numero di volte che questa parola è comparsa in titolo di tipo label (0 se non l'ho mai incontrata in questi label)
            p = (count + alpha) / (documents_in_type[label] + (2 * alpha)) #aggiungo alpha a numeratore per non calcolare mai log(0), aggiungo 2alpha a denominatore perché si
            l[label] += np.log(p)
        
    

    arr = np.array(l)
    
    mean_v = np.mean(arr)

    relative = arr - mean_v
    
    max_v = np.max(arr)
    min_v = np.min(arr)
    std_v = np.std(arr)
    

    new_feat = [max_v, min_v, std_v]

    
    res = np.concatenate((arr, relative))
    res = np.concatenate((res, np.array(new_feat)))
    return res




def find_document_frequency_in_type_article(text, index):
    diz_appeared = {}
    fields = text.split()
    for w in fields:
        article_encountered_words.add(w)

        
        if (not (w in diz_appeared.keys())):
            diz_appeared[w] = 1
            
            article_words[index][w] = article_words[index].get(w, 0) + 1
        
        overall_article_words[index][w] = overall_article_words[index].get(w, 0) + 1
             

#produce all dbg files
def fill_dict_article(df, index):

    mask = (df['label'] == index)
    df = df.loc[mask]
    
    df = df.drop('label', axis = 1)

    df["article"] = df["article"].apply(article_preprocessor)
    df["article"] = df["article"].apply(remove_stopwords)
    df["article"].apply(find_document_frequency_in_type_article, index = index)
    
    
    
    
def vectorize_article(text):
    n_features = 17
    if (text == ""):
        return np.zeros(n_features)
    
    
    
    l = []
    p = 0.0
    alpha = 1
    
    for i in range(7):
        l.append(0)

    already_found = {}

    fields = text.split(" ")
    
    
    for w in fields:
        if w in already_found.keys():
            continue
        
        else:
            already_found[w] = 1
            
        for i in range(7):
            count = article_words[i].get(w, 0) 
            p = (count + alpha) / (documents_in_type[i] + (2 * alpha))
            l[i] += np.log(p)
        
    

    arr = np.array(l)
    
    num_words = len(already_found)
    arr /= max(num_words, 1)
    
    mean_v = np.mean(arr)
    relative = arr - mean_v
    
    max_v = np.max(arr)
    min_v = np.min(arr)
    std_v = np.std(arr)
    new_feat = [max_v, min_v, std_v]

    
    res = np.concatenate((arr, relative))
    res = np.concatenate((res, np.array(new_feat)))
    return res




def extract_article_numbers(text):
    l = []
    
    imgs_number = text.count("img ")
    links_number = text.count("href=")

    
    pt = plain_text(text)
    pt = remove_stopwords(pt)
    word_count = len(pt.split(" "))
    word_count = np.log(1 + word_count)

    
    l.append(int(imgs_number > 0))
    l.append(int(links_number > 0))
    l.append(word_count)
    

    return np.array(l)



def set_label_to_article_words(threshold):
    article_fixed_labels = {}

    for w in article_encountered_words:
        n_found = 0
        found = -1
        for label in range(7):
            if (article_words[label].get(w, 0) > 0):
                n_found += 1
                found = label
        
        #se ho trovato un solo label con questa parola dentro e il numero di volte in cui compare in questo
        #tipo di documento è > treshold allora associo questa parola a questo label
        if (n_found == 1 and overall_article_words[found][w] >= threshold):
            article_fixed_labels[w] = found

        

        
    return article_fixed_labels




def set_label_to_title_words(threshold):
    title_fixed_labels = {}

    for w in title_encountered_words:
        n_found = 0
        found = -1
        for label in range(7):
            if (title_words[label].get(w, 0) > 0):
                n_found += 1
                found = label
        
        #se ho trovato un solo label con questa parola dentro e il numero di volte in cui compare in questo
        #tipo di documento è > treshold allora associo questa parola a questo label
        if (n_found == 1 and overall_title_words[found][w] >= threshold):
            title_fixed_labels[w] = found
            
    
    return title_fixed_labels



def set_clear_associations(article_title, article_fixed_labels, title_fixed_labels):
    vec = np.zeros(7)
    

    (article, title) = article_title.split("--SEPARATOR--")

    
    pt = article_preprocessor(article)
    pt = remove_stopwords(pt)
    
    for w in pt.split(" "):
        if (article_fixed_labels.get(w, -1) != -1):
            vec[article_fixed_labels[w]] = 1
            
    
    

    pt = article_preprocessor(title)
    pt = remove_stopwords(pt)
    
    for w in pt.split(" "):
        if (title_fixed_labels.get(w, -1) != -1):
            vec[title_fixed_labels[w]] = 1
        
        
        
    found = 0
    for i in range(7):
        if (vec[i] == 1):
            found += 1
                
                
    if (found > 1):
        return np.zeros(7)
    
    else:
        return vec
    
    
    
def find_document_frequency_in_type_source(source, index):
    
    if source in words_src[index].keys():
        words_src[index][source] += 1
        
    else:
        words_src[index][source] = 1
                
             

#produce all dbg files
def fill_dict_src(df, index):
    
    mask = (df['label'] == index)
    df = df.loc[mask]
    
    df = df.drop('label', axis = 1)

    df["source"].apply(find_document_frequency_in_type_source, index = index)
    
    
    
    
def vectorize_source(source):
    n_features = 7
    if (source == ""):
        return np.zeros(n_features)
    
    
    p = 0.0
    alpha = 1
    
    
    total_occurrencies = sum(words_src[label].get(source, 0) for label in range(7))
    vec = np.zeros(7)

    for c in range(7):
        #di tutti gli articoli con source {source}, quanti di questi avevano label {label}
        vec[c] = (words_src[c].get(source, 0) + alpha) / (total_occurrencies + 2 * alpha)

    #vec[0] = numero di volte che questa source è stata source di articoli di label 0 / numero di volte che questa source è stata source di articoli


    mean_v = np.mean(vec)
    relative = vec - mean_v
    
    max_v = np.max(vec)
    min_v = np.min(vec)
    std_v = np.std(vec)
    new_feat = [max_v, min_v, std_v]

    
    res = np.concatenate((vec, relative))
    res = np.concatenate((res, np.array(new_feat)))
    

    
    
    vec2 = np.zeros(7)

    for c in range(7):
        #di tutti gli articoli con source {source}, quanti di questi avevano label {label}
        vec2[c] = (words_src[c].get(source, 0) + alpha) / (documents_in_type[c] + 2 * alpha)

    #vec[0] = numero di volte che questa source è stata source di articoli di label 0 / numero di volte che questa source è stata source di articoli

    mean_v2 = np.mean(vec2)
    relative2 = vec2 - mean_v2
    
    max_v2 = np.max(vec)
    min_v2 = np.min(vec)
    std_v2 = np.std(vec)
    new_feat2 = [max_v2, min_v2, std_v2]

    
    res2 = np.concatenate((vec2, relative2))
    res2 = np.concatenate((res2, np.array(new_feat2)))
    

        
    return np.concatenate((res, res2))





























def main():
    
    df_train = pd.read_csv('development.csv')
    df_train = df_train.dropna(subset = ["article", "title"])
    
    df_test = pd.read_csv('evaluation.csv')
    
    y_train = df_train['label']

    
    

    #------ TRAIN PREPROCESSING --------
    article_threshold = 20
    title_threshold = 5


    print(f"Dimensioni originali : {df_train.shape}")
    
    df_train = df_train.drop_duplicates(subset = ["title", "article", "source", "label"], keep="first")
    print(f"Dimensioni tenendo i first duplicates : {df_train.shape}")
    
    df_train = df_train.drop_duplicates(subset = ["title", "article", "source"], keep=False)
    print(f"Dimensioni cancellando i conflittuali : {df_train.shape}")

    y_train = df_train['label']





    # PageRank
    print("starting page_rank encoding")
    series = df_train['page_rank'].apply(extract_page_rank_info)
    encoded_pr = pd.DataFrame(series.tolist(), index=df_train.index)
    print(f"encoded_pr shape: {encoded_pr.shape}")
    print("done with page_rank encoding")
        
        

    # Timestamp
    print("starting date encoding")
    series = df_train['timestamp'].apply(extract_day_of_the_year)
    encoded_date = pd.DataFrame(series.tolist(), index=df_train.index)
    print(f"encoded_date shape: {encoded_date.shape}")
    print("done with date encoding")



    # Title
    print("starting title encoding")
    df_train['title'] = df_train['title'].fillna("")
    

    for i in range(7):
        title_words.append({})
        overall_title_words.append({})
        documents_in_type.append(0)

        fill_dict_title(df_train, i)

    
    series = df_train['title']
    series = series.apply(article_preprocessor)
    series = series.apply(remove_stopwords)
    
    
    series = series.apply(vectorize_title)
    encoded_title = pd.DataFrame(series.tolist(), index=df_train.index)

    
    encoded_title = encoded_title.loc[:, 7:]
    print(f"encoded_title shape: {encoded_title.shape}")
    print("done with title encoding")




    # Article
    print("starting article encoding")
    df_train['article'] = df_train['article'].fillna("")
    
    mask = df_train["article"] == "\\N"
    df_train.loc[mask, "article"] = df_train.loc[mask, "title"]
    

    for i in range(7):
        article_words.append({})
        overall_article_words.append({})
        
        fill_dict_article(df_train, i)
        

    series = df_train['article']


    series = series.apply(article_preprocessor)
    series = series.apply(remove_stopwords)
    series = series.apply(vectorize_article)

    encoded_article = pd.DataFrame(series.tolist(), index=df_train.index)
    encoded_article = encoded_article.loc[:, 7:]
    print(f"encoded_article shape: {encoded_article.shape}")
    print("done with article encoding")
        




    # Article extra
    print("starting article_extra encoding")
    df_train['article'] = df_train['article'].fillna("")
    
    
    series = df_train['article'].apply(extract_article_numbers)
    encoded_article_extra = pd.DataFrame(series.tolist(), index=df_train.index)
    print(f"encoded_article_extra shape: {encoded_article_extra.shape}")
    print("done with article_extra encoding")
        
        

    # Article + Title
    print("starting association encoding")
    #Fondamentalmente qui determino se nel dataset esistono delle parole (negli articoli e poi nei titoli) che compaiono solo in articoli
    #di un certo tipo, ma lo faccio solo se queste parole "magiche" sono comparse almeno treshold volte
    
    #tipo se la parola 'bilancia' è comparsa solo in articoli di tecnologia, ma solo una volta, potrebbe essere una coincidenza...
    #se invece la parola 'endosperma' è comparsa in articoli di health 20 volte (e mai negli altri tipi di articoli) allora
    #forse vale la pena associarla ad health


    article_fixed_labels = set_label_to_article_words(article_threshold)
    
    title_fixed_labels = set_label_to_title_words(title_threshold)
    
    
    
    series = df_train['article'] + "--SEPARATOR--" + df_train['title']
        
        
    series = series.apply(set_clear_associations, article_fixed_labels = article_fixed_labels, title_fixed_labels = title_fixed_labels)
    encoded_association = pd.DataFrame(series.tolist(), index=df_train.index)
    print(f"encoded_association shape: {encoded_association.shape}")
    print("done with encoded_association encoding")



    # Source
    print("starting source encoding")
    df_train['source'] = df_train['source'].fillna("")



    for i in range(7):
        words_src.append({})

        fill_dict_src(df_train, i)
        
    
    series = df_train['source']
    series = series.apply(vectorize_source)
    encoded_src = pd.DataFrame(series.tolist(), index=df_train.index)
    
    #al momento gli sto lasciando le feature che secondo me sono le più importanti
    encoded_src = encoded_src.loc[:, list(range(7, 17)) + list(range(24, 34))]
    print(f"encoded_src shape: {encoded_src.shape}")
    print("done with source encoding")









    # ----- Stacking up everything -------

    train_encoded_df = pd.concat([encoded_pr, encoded_date, encoded_title, encoded_article, encoded_article_extra, encoded_association ,encoded_src], axis=1)
    print(f"train encoded_df shape: {train_encoded_df.shape}")



















    #------ TEST PREPROCESSING --------

    # PageRank
    series = df_test['page_rank'].apply(extract_page_rank_info)
    encoded_pr = pd.DataFrame(series.tolist(), index=df_test.index)
        


    # Timestamp
    series = df_test['timestamp'].apply(extract_day_of_the_year)
    encoded_date = pd.DataFrame(series.tolist(), index=df_test.index)



    # Title
    df_test['title'] = df_test['title'].fillna("")

    series = df_test['title']
    series = series.apply(article_preprocessor)
    series = series.apply(remove_stopwords)
    series = series.apply(vectorize_title)

    encoded_title = pd.DataFrame(series.tolist(), index=df_test.index)
    encoded_title = encoded_title.loc[:, 7:]


    # Article
    df_test['article'] = df_test['article'].fillna("")
    
    mask = df_test["article"] == "\\N"
    df_test.loc[mask, "article"] = df_test.loc[mask, "title"]


    series = df_test['article']


    series = series.apply(article_preprocessor)
    series = series.apply(remove_stopwords)
    series = series.apply(vectorize_article)

    encoded_article = pd.DataFrame(series.tolist(), index=df_test.index)
    encoded_article = encoded_article.loc[:, 7:]
        



    # Article exta
    series = df_test['article'].fillna("").apply(extract_article_numbers)
    encoded_article_extra = pd.DataFrame(series.tolist(), index=df_test.index)
        
        
    # Article + Title
    series = df_test['article'] + "--SEPARATOR--" + df_test['title']
    series = series.apply(set_clear_associations, article_fixed_labels = article_fixed_labels, title_fixed_labels = title_fixed_labels)
    encoded_association = pd.DataFrame(series.tolist(), index=df_test.index)



    # Source
    df_test['source'] = df_test['source'].fillna("")

    series = df_test['source']
    series = series.apply(vectorize_source)
    encoded_src = pd.DataFrame(series.tolist(), index=df_test.index)
    encoded_src = encoded_src.loc[:, list(range(7, 17)) + list(range(24, 34))]







    # ----- Stacking up everything -------

    test_encoded_df = pd.concat([encoded_pr, encoded_date, encoded_title, encoded_article, encoded_article_extra, encoded_association, encoded_src], axis=1)
    print(f"test encoded_df shape: {test_encoded_df.shape}")







    clf = RandomForestClassifier(
        n_estimators = 1200,
        criterion = 'log_loss',
        max_depth = 35,
        min_samples_split = 10,
        min_samples_leaf = 2,
        max_features = 'sqrt',
        class_weight = "balanced",
        n_jobs = -1,
        random_state = 42
    )


    clf.fit(train_encoded_df, y_train)
    y_pred = clf.predict(test_encoded_df)







            
            
            

    submission = pd.DataFrame({
        'Id': np.arange(y_pred.shape[0]),
        'Predicted': y_pred
    })

    submission.to_csv('./predictions.csv', index=False)
        
        
        
        
        
        
        
main()