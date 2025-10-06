from tkinter import messagebox, Button, Text, filedialog, simpledialog, Tk, END, Label, Scrollbar
import tkinter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout, LSTM, Conv2D, MaxPooling2D, Flatten, BatchNormalization
import keras.layers
from sklearn import preprocessing
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from keras.models import Sequential
from keras.layers import Flatten
from keras.layers import Dense,Activation,Dropout
from sklearn.preprocessing import OneHotEncoder
import keras.layers

from keras.layers import Convolution2D
from keras.layers import MaxPooling2D
from keras.layers import Flatten
from keras.layers import Dense,Activation,BatchNormalization,Dropout

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pyswarms as ps
from SwarmPackagePy import testFunctions as tf
from sklearn import linear_model

from tkinter import Button
from tkinter import messagebox, Button, Text, filedialog, simpledialog, Tk
import tkinter
from tkinter import Tk, Text, Button, filedialog, messagebox



main = tkinter.Tk()
main.title("Artificial Intelligence based Cyber security threats identification in Financial Institutions using Machine learning ") #designing main screen
main.geometry("1300x1200")

le = preprocessing.LabelEncoder()
global filename
global feature_extraction
#global X, Y
global doc
global label_names
global X_train, X_test, y_train, y_test
global lstm_acc,cnn_acc,svm_acc,knn_acc,dt_acc,random_acc,nb_acc
global lstm_precision,cnn_precision,svm_precision,knn_precision,dt_precision,random_precision,nb_precision
global lstm_recall,cnn_recall,svm_recall,knn_recall,random_recall,nb_recall
global lstm_fm,cnn_fm,svm_fm,knn_fm,dt_fm,random_fm,nb_fm

global pso_recall, pso_accuracy, pso_fmeasure, pso_precision

classifier = linear_model.LogisticRegression(max_iter=1000)

def upload():
    global filename
    global X, Y
    global doc
    global label_names
    filename = filedialog.askopenfilename(initialdir = "datasets")
    dataset = pd.read_csv(filename)
    label_names = dataset.labels.unique()
    dataset['labels'] = le.fit_transform(dataset['labels'])
    cols = dataset.shape[1]
    cols = cols - 1
    X = dataset.values[:, 0:cols] 
    Y = dataset.values[:, cols]
    Y = Y.astype('int')
    doc = []
    for i in range(len(X)):
        strs = ''
        for j in range(len(X[i])):
            strs+=str(X[i,j])+" "
        doc.append(strs.strip())
 
    text.delete('1.0', END)
    text.insert(END,filename+' Loaded')
    text.insert(END,"Total dataset size : "+str(len(dataset)))
    
def tfidf():
    global X
    global feature_extraction
    global doc
    
    if 'doc' not in globals() or doc is None or len(doc) == 0:
        text.delete('1.0', END)
        text.insert(END,'Please upload dataset first before running TF-IDF processing')
        return
        
    feature_extraction = TfidfVectorizer()
    tfidf = feature_extraction.fit_transform(doc)
    X = tfidf.toarray()
    text.delete('1.0', END)
    text.insert(END,'TF-IDF processing completed\n\n')
    print(str(X))
    

def eventVector():
    global X_train, X_test, y_train, y_test
    if 'X' not in globals() or X is None:
        text.delete('1.0', END)
        text.insert(END,'Please run TF-IDF processing first')
        return
        
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    text.delete('1.0', END)
    text.insert(END,'Total unique events found in dataset are\n\n')
    text.insert(END,str(label_names)+"\n\n")
    text.insert(END,"Total dataset size : "+str(len(X))+"\n")
    text.insert(END,"Data used for training : "+str(len(X_train))+"\n")
    text.insert(END,"Data used for testing  : "+str(len(X_test))+"\n")
    text.insert(END,"Number of unique labels: "+str(len(set(Y)))+"\n")

def neuralNetwork():
    text.delete('1.0', END)
    global lstm_acc, lstm_precision, lstm_fm, lstm_recall
    global cnn_acc, cnn_precision, cnn_fm, cnn_recall
    
    try:
        if 'X' not in globals() or X is None or 'Y' not in globals() or Y is None:
            text.insert(END, 'Please upload and preprocess dataset first')
            return
            
        # Convert data to float32 for better compatibility
        X_data = np.array(X, dtype=np.float32)
        Y_reshaped = np.array(Y, dtype=np.int32).reshape(-1, 1)
        
        # Split data
        X_train1, X_test1, y_train_orig, y_test_orig = train_test_split(X_data, Y_reshaped, test_size=0.2, random_state=42)
        
        # One-hot encode labels with dense output
        enc = OneHotEncoder(sparse_output=False)
        y_train1 = enc.fit_transform(y_train_orig).astype(np.float32)
        y_test1 = enc.transform(y_test_orig).astype(np.float32)
        
        # Normalize input features
        X_train1 = X_train1 / np.max(np.abs(X_train1))
        X_test1 = X_test1 / np.max(np.abs(X_test1))
        
        # Reshape input data for LSTM
        X_train2 = np.reshape(X_train1, (X_train1.shape[0], X_train1.shape[1], 1))
        X_test2 = np.reshape(X_test1, (X_test1.shape[0], X_test1.shape[1], 1))
        
        # LSTM Model with improved architecture
        model = Sequential([
            keras.layers.LSTM(64, input_shape=(X_train1.shape[1], 1), return_sequences=True),
            keras.layers.LSTM(32),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(y_train1.shape[1], activation='softmax')
        ])
        
        model.compile(
            loss='categorical_crossentropy',
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        # Train LSTM with early stopping
        batch_size = min(32, len(X_train1))
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        )
        
        hist = model.fit(
            X_train2, y_train1,
            epochs=10,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # LSTM Predictions with error handling
        try:
            lstm_pred = model.predict(X_test2, batch_size=batch_size)
            lstm_pred_classes = np.argmax(lstm_pred, axis=1)
            y_test_classes = np.argmax(y_test1, axis=1)
            
            lstm_acc = accuracy_score(y_test_classes, lstm_pred_classes) * 100
            lstm_precision = precision_score(y_test_classes, lstm_pred_classes, average='macro', zero_division=1) * 100
            lstm_recall = recall_score(y_test_classes, lstm_pred_classes, average='macro', zero_division=1) * 100
            lstm_fm = f1_score(y_test_classes, lstm_pred_classes, average='macro', zero_division=1) * 100
            
            text.insert(END, "Deep Learning LSTM Results:\n\n")
            text.insert(END, f"Accuracy  : {lstm_acc:.2f}%\n")
            text.insert(END, f"Precision : {lstm_precision:.2f}%\n")
            text.insert(END, f"Recall    : {lstm_recall:.2f}%\n")
            text.insert(END, f"F-measure : {lstm_fm:.2f}%\n\n")
        except Exception as e:
            text.insert(END, f"Error in LSTM prediction: {str(e)}\n")
            lstm_acc = lstm_precision = lstm_recall = lstm_fm = None
        
        # CNN Model with improved architecture
        cnn_model = Sequential([
            Dense(512, input_shape=(X_train1.shape[1],)),
            Activation('relu'),
            Dropout(0.3),
            Dense(256),
            Activation('relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128),
            Activation('relu'),
            Dropout(0.2),
            Dense(y_train1.shape[1]),
            Activation('softmax')
        ])
        
        cnn_model.compile(
            loss='categorical_crossentropy',
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        # Train CNN with early stopping
        hist_cnn = cnn_model.fit(
            X_train1, y_train1,
            epochs=10,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # CNN Predictions with error handling
        try:
            cnn_pred = cnn_model.predict(X_test1, batch_size=batch_size)
            cnn_pred_classes = np.argmax(cnn_pred, axis=1)
            
            cnn_acc = accuracy_score(y_test_classes, cnn_pred_classes) * 100
            cnn_precision = precision_score(y_test_classes, cnn_pred_classes, average='macro', zero_division=1) * 100
            cnn_recall = recall_score(y_test_classes, cnn_pred_classes, average='macro', zero_division=1) * 100
            cnn_fm = f1_score(y_test_classes, cnn_pred_classes, average='macro', zero_division=1) * 100
            
            text.insert(END, "Deep Learning CNN Results:\n\n")
            text.insert(END, f"Accuracy  : {cnn_acc:.2f}%\n")
            text.insert(END, f"Precision : {cnn_precision:.2f}%\n")
            text.insert(END, f"Recall    : {cnn_recall:.2f}%\n")
            text.insert(END, f"F-measure : {cnn_fm:.2f}%\n")
        except Exception as e:
            text.insert(END, f"Error in CNN prediction: {str(e)}\n")
            cnn_acc = cnn_precision = cnn_recall = cnn_fm = None
            
    except Exception as e:
        text.insert(END, f"\nError in neural network processing: {str(e)}\n")
        lstm_acc = lstm_precision = lstm_recall = lstm_fm = None
        cnn_acc = cnn_precision = cnn_recall = cnn_fm = None

def svmClassifier():
    global svm_acc,svm_precision,svm_fm,svm_recall
    
    if 'X_train' not in globals() or X_train is None:
        text.delete('1.0', END)
        text.insert(END,'Please generate event vector first')
        return
        
    try:
        cls = svm.SVC(kernel='linear')
        cls.fit(X_train, y_train)
        prediction_data = cls.predict(X_test)
        svm_acc = accuracy_score(y_test, prediction_data)*100
        svm_precision = precision_score(y_test, prediction_data, average='macro', zero_division=1) * 100
        svm_recall = recall_score(y_test, prediction_data, average='macro', zero_division=1) * 100
        svm_fm = f1_score(y_test, prediction_data, average='macro', zero_division=1) * 100
        
        text.delete('1.0', END)
        text.insert(END,"SVM Classification Results:\n")
        text.insert(END,f"Accuracy  : {svm_acc:.2f}%\n")
        text.insert(END,f"Precision : {svm_precision:.2f}%\n")
        text.insert(END,f"Recall    : {svm_recall:.2f}%\n")
        text.insert(END,f"F-measure : {svm_fm:.2f}%\n")
    except Exception as e:
        text.insert(END,f"\nError in SVM classification: {str(e)}\n")
    text.insert(END,"\nSVM Accuracy\n")
    text.insert(END,"SVM Precision : "+str(svm_precision)+"\n")
    text.insert(END,"SVM Recall : "+str(svm_recall)+"\n")
    text.insert(END,"SVM FMeasure : "+str(svm_fm)+"\n")
    text.insert(END,"SVM Accuracy : "+str(svm_acc)+"\n")

def knn():
    global knn_precision
    global knn_recall
    global knn_fm
    global knn_acc
    #text.delete('1.0', END)
    cls = KNeighborsClassifier(n_neighbors = 10) 
    cls.fit(X_train, y_train) 
    text.insert(END,"\nKNN Prediction Results\n") 
    prediction_data = cls.predict(X_test)
    knn_precision = precision_score(y_test, prediction_data,average='macro') * 100
    knn_recall = recall_score(y_test, prediction_data,average='macro') * 100
    knn_fm = f1_score(y_test, prediction_data,average='macro') * 100
    knn_acc = accuracy_score(y_test,prediction_data)*100
    text.insert(END,"KNN Precision : "+str(knn_precision)+"\n")
    text.insert(END,"KNN Recall : "+str(knn_recall)+"\n")
    text.insert(END,"KNN FMeasure : "+str(knn_fm)+"\n")
    text.insert(END,"KNN Accuracy : "+str(knn_acc)+"\n")

def randomForest():
    #text.delete('1.0', END)
    global random_acc
    global random_precision
    global random_recall
    global random_fm
    cls = RandomForestClassifier(n_estimators=5, random_state=0)
    cls.fit(X_train, y_train)
    text.insert(END,"\nRandom Forest Prediction Results\n") 
    prediction_data = cls.predict(X_test)
    random_precision = precision_score(y_test, prediction_data,average='macro') * 100
    random_recall = recall_score(y_test, prediction_data,average='macro') * 100
    random_fm = f1_score(y_test, prediction_data,average='macro') * 100
    random_acc = accuracy_score(y_test,prediction_data)*100
    text.insert(END,"Random Forest Precision : "+str(random_precision)+"\n")
    text.insert(END,"Random Forest Recall : "+str(random_recall)+"\n")
    text.insert(END,"Random Forest FMeasure : "+str(random_fm)+"\n")
    text.insert(END,"Random Forest Accuracy : "+str(random_acc)+"\n")


def naiveBayes():
    global nb_precision
    global nb_recall
    global nb_fm
    global nb_acc
    #text.delete('1.0', END)
    cls = BernoulliNB(binarize=0.0)
    cls.fit(X_train, y_train)
    text.insert(END,"\nNaive Bayes Prediction Results\n") 
    prediction_data = cls.predict(X_test)
    nb_precision = precision_score(y_test, prediction_data,average='macro') * 100
    nb_recall = recall_score(y_test, prediction_data,average='macro') * 100
    nb_fm = f1_score(y_test, prediction_data,average='macro') * 100
    nb_acc = accuracy_score(y_test,prediction_data)*100
    text.insert(END,"Naive Bayes Precision : "+str(nb_precision)+"\n")
    text.insert(END,"Naive Bayes Recall : "+str(nb_recall)+"\n")
    text.insert(END,"Naive Bayes FMeasure : "+str(nb_fm)+"\n")
    text.insert(END,"Naive Bayes Accuracy : "+str(nb_acc)+"\n")
    

def f_per_particle(m, alpha):
    global X
    global Y
    global classifier
    y = Y
    total_features = 1037
    if np.count_nonzero(m) == 0:
        X_subset = X
    else:
        X_subset = X[:,m==1]
    classifier.fit(X_subset, y)
    P = (classifier.predict(X_subset) == y).mean()
    j = (alpha * (1.0 - P) + (1.0 - alpha) * (1 - (X_subset.shape[1] / total_features)))
    return j

def f(x, alpha=0.88):
    n_particles = x.shape[0]
    j = [f_per_particle(x[i], alpha) for i in range(n_particles)]
    return np.array(j)



    

def decisionTree():
    #text.delete('1.0', END)
    global dt_acc
    global dt_precision
    global dt_recall
    global dt_fm
    cls = DecisionTreeClassifier(criterion = "entropy", splitter = "random", max_depth = 3,  min_samples_split = 50, min_samples_leaf = 20, max_features = 5)
    cls.fit(X_train, y_train)
    text.insert(END,"\nDecision Tree Prediction Results\n") 
    prediction_data = cls.predict(X_test) 
    dt_precision = precision_score(y_test, prediction_data,average='macro') * 100
    dt_recall = recall_score(y_test, prediction_data,average='macro') * 100
    dt_fm = f1_score(y_test, prediction_data,average='macro') * 100
    dt_acc = accuracy_score(y_test,prediction_data)*100
    text.insert(END,"Decision Tree Precision : "+str(dt_precision)+"\n")
    text.insert(END,"Decision Tree Recall : "+str(dt_recall)+"\n")
    text.insert(END,"Decision Tree FMeasure : "+str(dt_fm)+"\n")
    text.insert(END,"Decision Tree Accuracy : "+str(dt_acc)+"\n")

def graph():
    try:
        # Initialize metrics if they don't exist
        required_metrics = ['knn_acc', 'nb_acc', 'dt_acc', 'svm_acc', 'random_acc']
        missing = [metric for metric in required_metrics if not hasattr(globals(), metric) or globals()[metric] is None]
        
        if missing:
            text.delete('1.0', END)
            text.insert(END, f'Please run the following classifiers first: {", ".join(m.split("_")[0].upper() for m in missing)}\n')
            return
            
        height = [knn_acc, nb_acc, dt_acc, svm_acc, random_acc]
        bars = ('KNN', 'NB', 'DT', 'SVM', 'RF')
        y_pos = np.arange(len(bars))
        
        plt.figure(figsize=(10,6))
        plt.bar(y_pos, height)
        plt.xticks(y_pos, bars)
        plt.ylabel('Accuracy (%)')
        plt.title('Classifier Accuracy Comparison')
        plt.show()
    except Exception as e:
        text.delete('1.0', END)
        text.insert(END, f'Error generating graph: {str(e)}\n')

def precisiongraph():
    try:
        required_metrics = ['knn_precision', 'nb_precision', 'dt_precision', 'svm_precision', 'random_precision']
        missing = [metric for metric in required_metrics if metric not in globals() or globals()[metric] is None]
        
        if missing:
            text.delete('1.0', END)
            text.insert(END, f'Please run the following classifiers first: {", ".join(m.split("_")[0].upper() for m in missing)}\n')
            return
            
        height = [knn_precision, nb_precision, dt_precision, svm_precision, random_precision]
        bars = ('KNN', 'NB', 'DT', 'SVM', 'RF')
        y_pos = np.arange(len(bars))
        
        plt.figure(figsize=(10,6))
        plt.bar(y_pos, height)
        plt.xticks(y_pos, bars)
        plt.ylabel('Precision (%)')
        plt.title('Classifier Precision Comparison')
        plt.show()
    except Exception as e:
        text.delete('1.0', END)
        text.insert(END, f'Error generating precision graph: {str(e)}\n')

def recallgraph():
    try:
        required_metrics = ['knn_recall', 'nb_recall', 'dt_recall', 'svm_recall', 'random_recall']
        missing = [metric for metric in required_metrics if metric not in globals() or globals()[metric] is None]
        
        if missing:
            text.delete('1.0', END)
            text.insert(END, f'Please run the following classifiers first: {", ".join(m.split("_")[0].upper() for m in missing)}\n')
            return
            
        height = [knn_recall, nb_recall, dt_recall, svm_recall, random_recall]
        bars = ('KNN', 'NB', 'DT', 'SVM', 'RF')
        y_pos = np.arange(len(bars))
        
        plt.figure(figsize=(10,6))
        plt.bar(y_pos, height)
        plt.xticks(y_pos, bars)
        plt.ylabel('Recall (%)')
        plt.title('Classifier Recall Comparison')
        plt.show()
    except Exception as e:
        text.delete('1.0', END)
        text.insert(END, f'Error generating recall graph: {str(e)}\n')

def fmeasuregraph():
    try:
        required_metrics = ['knn_fm', 'nb_fm', 'dt_fm', 'svm_fm', 'random_fm']
        missing = [metric for metric in required_metrics if metric not in globals() or globals()[metric] is None]
        
        if missing:
            text.delete('1.0', END)
            text.insert(END, f'Please run the following classifiers first: {", ".join(m.split("_")[0].upper() for m in missing)}\n')
            return
            
        height = [knn_fm, nb_fm, dt_fm, svm_fm, random_fm]
        bars = ('KNN', 'NB', 'DT', 'SVM', 'RF')
        y_pos = np.arange(len(bars))
        
        plt.figure(figsize=(10,6))
        plt.bar(y_pos, height)
        plt.xticks(y_pos, bars)
        plt.ylabel('F-measure (%)')
        plt.title('Classifier F-measure Comparison')
        plt.show()
    except Exception as e:
        text.delete('1.0', END)
        text.insert(END, f'Error generating F-measure graph: {str(e)}\n')  

font = ('times', 16, 'bold')
title = Label(main, text='Artificial Intelligence based Cyber security threats identification in Financial Institutions using Machine learning ')
title.config(bg='darkviolet', fg='gold')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)


font1 = ('times', 12, 'bold')
uploadButton = Button(main, text="Upload Train Dataset", command=upload)
uploadButton.place(x=50,y=550)
uploadButton.config(font=font1)  

preprocessButton = Button(main, text="Run Preprocessing TF-IDF Algorithm", command=tfidf)
preprocessButton.place(x=240,y=550)
preprocessButton.config(font=font1) 

eventButton = Button(main, text="Generate Event Vector", command=eventVector)
eventButton.place(x=535,y=550)
eventButton.config(font=font1) 

nnButton = Button(main, text="Neural Network Profiling", command=neuralNetwork)
nnButton.place(x=730,y=550)
nnButton.config(font=font1)

svmButton = Button(main, text="Run SVM Algorithm", command=svmClassifier)
svmButton.place(x=950,y=550)
svmButton.config(font=font1)

knnButton = Button(main, text="Run KNN Algorithm", command=knn)
knnButton.place(x=1130,y=550)
knnButton.config(font=font1)

rfButton = Button(main, text="Run Random Forest Algorithm", command=randomForest)
rfButton.place(x=50,y=600)
rfButton.config(font=font1)

nbButton = Button(main, text="Run Naive Bayes Algorithm", command=naiveBayes)
nbButton.place(x=320,y=600)
nbButton.config(font=font1)

dtButton = Button(main, text="Run Decision Tree Algorithm", command=decisionTree)
dtButton.place(x=570,y=600)
dtButton.config(font=font1)



graphButton = Button(main, text="Accuracy Comparison Graph", command=graph)
graphButton.place(x=1080,y=600)
graphButton.config(font=font1)

precisionButton = Button(main, text="Precision Comparison Graph", command=precisiongraph)
precisionButton.place(x=50,y=650)
precisionButton.config(font=font1)

precisionButton = Button(main, text="Recall Comparison Graph", command=recallgraph)
precisionButton.place(x=320,y=650)
precisionButton.config(font=font1)

fmButton = Button(main, text="FMeasure Comparison Graph", command=fmeasuregraph)
fmButton.place(x=570,y=650)
fmButton.config(font=font1)

main.config(bg='turquoise')
main.mainloop()
