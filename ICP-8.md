# Program 1

1.	Use the use case in the class:
a.	Add more Dense layers to the existing code and check how the accuracy changes.

# Program Description
1. The first step is to import all the necessary libraries required for the reading and applying sequential model to the dataset.
2. to train the neural network to predict the probability of diabetes
3. Random seed is defined for reproducibility
4. The dataset is loaded
5. The data set is split into input (X) and output (Y). X are inputs and Y is the output, then x and y are split into training and testing groups using sklearns built-in train_test_split function. The testing portion will be 25% of the total dataset and the neural network will use the other 75% to train itself.
6. The model (neural network) is created in a sequential manner using Keras functional API. Dense(fully connected) layers are added one by one specifying activation function.
7.The testing data is run through the model to get an accuracy score. It is defined to repeat this 150 times to fine tune the neural weights of the model.
8. The model is then evaluated on all the test data to check its final accuracy. We found that this neural network has an accuracy of 83% when multiple dense layers are used like 1000 neurons and 500 neurons.
9. The accuracy is 78% when single dense layer of 1000 neurons is used.

# Program Source Code

import keras
from keras.models import Sequential
from keras.layers import Dense
import numpy
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split


-fix random seed for reproducibility
seed = 155
numpy.random.seed(seed)

-load  dataset
dataset = pd.read_csv("C:/Users/Devna Chaturvedi/Desktop/ICP 8/DeepLearning_Lesson1/diabetes.csv", header=None).values
data=pd.DataFrame(dataset) #data is panda but dataset is something else
print(data.head())
-split into input (X ie dependent variables) and output (Y ie independent variables) variables
X = dataset[:,0:8]   #0-8 columns are dependent variables - remember 8th column is not included
Y = dataset[:,8]     #8 column is independent variable
X_train, X_test, Y_train, Y_test = train_test_split(dataset[:,0:8], dataset[:,8],
                                                    test_size=0.25, random_state=87)
-create model
my_first_nn = Sequential()
-my_first_nn.add(Dense(1000, input_dim=8, init='uniform', activation='relu')) # 1000 neurons
-my_first_nn.add(Dense(100, init='uniform', activation='tanh'))
my_first_nn.add(Dense(500, init='uniform', activation='relu')) # 500 neurons

my_first_nn.add(Dense(1, init='uniform', activation='sigmoid')) # 1 output neuron

-Compile model
my_first_nn.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Fit the model
my_first_nn.fit(X, Y, nb_epoch=150, batch_size=10,  verbose=2) # 150 epoch, 10 batch size, verbose = 2

# evaluate the model
scores = my_first_nn.evaluate(X, Y)
print("%s: %.2f%%" % (my_first_nn.metrics_names[1], scores[1]*100))

# calculate predictions
predictions = my_first_nn.predict(X)    # predicting Y only using X
print(predictions)

# Round predictions
rounded = [int(numpy.round(x, 0)) for x in predictions]
print(rounded)

print("Rounded type: ", type(rounded)) # rounded is a 'list' class
print("Shape of rounded: ", len(rounded))
print("Dataset type: ", type(dataset)) # numpy array?
print("Shape of dataset: ", dataset.shape)

# Turn rounded from a 'list' class into a numpy array
newRounded = numpy.array(rounded)
print("Rounded type: ", type(newRounded))

# Add the rounded numpy array (called newRounded) to the end of the dataset numpy array
newDataset = numpy.column_stack((dataset, newRounded))


df_confusion = pd.crosstab(Y, newRounded, rownames=['Actual'], colnames=['Predicted'], margins=True)

print(df_confusion)

Output:

Part of the output is shown here:

 32/768 [>.............................] - ETA: 0s
768/768 [==============================] - 0s 25us/step
accuracy: 79.17%

Program 2:

Change the data source to Breast Cancer dataset * available in the source folder and make required changes

Program Description

1. The first step is to import all the necessary libraries required for the reading and applying sequential model to the dataset.
2. to train the neural network to predict the type of breast cancer
3. The dataset is loaded
4. The sequential model is created by creating dense layers for input layer with input dimension of 30.
5. The hidden layer is created and an output layer is created.
6. The model (neural network) is created in a sequential manner using Keras functional API. Dense(fully connected) layers are added one by one specifying activation function.
7.The testing data is run through the model to get an accuracy score. It is defined to repeat this 150 times to fine tune the neural weights of the model.
8. The train_test_ split function is used to train and test the data.
9. The accuracy achieved is 87.79 %.

Program Source Code

# Importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Importing data
dataset = pd.read_csv("C:/Users/Devna Chaturvedi/Desktop/ICP 8/DeepLearning_Lesson1/Breas Cancer.csv")
del dataset['Unnamed: 32']
X = dataset.iloc[:, 2:].values
y = dataset.iloc[:, 1].values

# Encoding categorical data
from sklearn.preprocessing import LabelEncoder
labelencoder_X_1 = LabelEncoder()
y = labelencoder_X_1.fit_transform(y)

# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.1, random_state = 0)

import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout
# Initialising the ANN
classifier = Sequential()
# Adding the input layer and the first hidden layer
classifier.add(Dense(activation="relu", input_dim=30, units=16, kernel_initializer="uniform"))
# Adding dropout to prevent overfitting
classifier.add(Dropout(p=0.1))
# Adding the second hidden layer
classifier.add(Dense(output_dim=16, init='uniform', activation='relu'))
# classifier.add(Dense(1000, input_dim=8, init='uniform', activation='relu')) # 1000 neurons
# Adding dropout to prevent overfitting
classifier.add(Dropout(p=0.1))
# Adding the output layer
classifier.add(Dense(output_dim=1, init='uniform', activation='sigmoid'))
classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# Fitting the ANN to the Training set
classifier.fit(X_train, y_train, batch_size=100, nb_epoch=150)
# Long scroll ahead but worth
# The batch size and number of epochs have been set using trial and error. Still looking for more efficient ways. Open to suggestions.
# Predicting the Test set results
y_pred = classifier.predict(X_test)
y_pred = (y_pred > 0.5)
# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print("Our accuracy is {}%".format(((cm[0][0] + cm[1][1])/57)*100))

Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Program 1 ICP 8.py"
Using TensorFlow backend.
2020-07-02 13:16:27.054008: I tensorflow/core/platform/cpu_feature_guard.cc:142] Your CPU supports instructions that this TensorFlow binary was not compiled to use: AVX AVX2
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Program 1 ICP 8.py:30: UserWarning: Update your `Dropout` call to the Keras 2 API: `Dropout(rate=0.1)`
  classifier.add(Dropout(p=0.1))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Program 1 ICP 8.py:32: UserWarning: Update your `Dense` call to the Keras 2 API: `Dense(activation="relu", units=16, kernel_initializer="uniform")`
  classifier.add(Dense(output_dim=16, init='uniform', activation='relu'))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Program 1 ICP 8.py:35: UserWarning: Update your `Dropout` call to the Keras 2 API: `Dropout(rate=0.1)`
  classifier.add(Dropout(p=0.1))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Program 1 ICP 8.py:37: UserWarning: Update your `Dense` call to the Keras 2 API: `Dense(activation="sigmoid", units=1, kernel_initializer="uniform")`
  classifier.add(Dense(output_dim=1, init='uniform', activation='sigmoid'))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Program 1 ICP 8.py:40: UserWarning: The `nb_epoch` argument in `fit` has been renamed `epochs`.
  classifier.fit(X_train, y_train, batch_size=100, nb_epoch=150)
Epoch 1/150

100/512 [====>.........................] - ETA: 0s - loss: 0.7256 - accuracy: 0.5600
512/512 [==============================] - 0s 261us/step - loss: 0.6994 - accuracy: 0.4961
Epoch 2/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6756 - accuracy: 0.4200
512/512 [==============================] - 0s 14us/step - loss: 0.6794 - accuracy: 0.3867
Epoch 3/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6626 - accuracy: 0.4300
512/512 [==============================] - 0s 14us/step - loss: 0.6742 - accuracy: 0.3730
Epoch 4/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6711 - accuracy: 0.3900
512/512 [==============================] - 0s 14us/step - loss: 0.6660 - accuracy: 0.4121
Epoch 5/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6677 - accuracy: 0.4800
512/512 [==============================] - 0s 14us/step - loss: 0.6651 - accuracy: 0.4727
Epoch 6/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6652 - accuracy: 0.5000
512/512 [==============================] - 0s 14us/step - loss: 0.6516 - accuracy: 0.4629
Epoch 7/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6483 - accuracy: 0.4200
512/512 [==============================] - 0s 11us/step - loss: 0.6473 - accuracy: 0.4277
Epoch 8/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6544 - accuracy: 0.4000
512/512 [==============================] - 0s 14us/step - loss: 0.6302 - accuracy: 0.5762
Epoch 9/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6386 - accuracy: 0.7100
512/512 [==============================] - 0s 12us/step - loss: 0.6167 - accuracy: 0.7266
Epoch 10/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6270 - accuracy: 0.6900
512/512 [==============================] - 0s 12us/step - loss: 0.5857 - accuracy: 0.7637
Epoch 11/150

100/512 [====>.........................] - ETA: 0s - loss: 0.5793 - accuracy: 0.7900
512/512 [==============================] - 0s 12us/step - loss: 0.5609 - accuracy: 0.8457
Epoch 12/150

100/512 [====>.........................] - ETA: 0s - loss: 0.5500 - accuracy: 0.8200
512/512 [==============================] - 0s 14us/step - loss: 0.5235 - accuracy: 0.8438
Epoch 13/150

100/512 [====>.........................] - ETA: 0s - loss: 0.5108 - accuracy: 0.8400
512/512 [==============================] - 0s 14us/step - loss: 0.4928 - accuracy: 0.8574
Epoch 14/150

100/512 [====>.........................] - ETA: 0s - loss: 0.4405 - accuracy: 0.9000
512/512 [==============================] - 0s 12us/step - loss: 0.4611 - accuracy: 0.8418
Epoch 15/150

100/512 [====>.........................] - ETA: 0s - loss: 0.4328 - accuracy: 0.8800
512/512 [==============================] - 0s 14us/step - loss: 0.4246 - accuracy: 0.8477
Epoch 16/150

100/512 [====>.........................] - ETA: 0s - loss: 0.4396 - accuracy: 0.8300
512/512 [==============================] - 0s 12us/step - loss: 0.4055 - accuracy: 0.8730
Epoch 17/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3501 - accuracy: 0.9000
512/512 [==============================] - 0s 14us/step - loss: 0.3855 - accuracy: 0.8652
Epoch 18/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3785 - accuracy: 0.8700
512/512 [==============================] - 0s 11us/step - loss: 0.3823 - accuracy: 0.8555
Epoch 19/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3366 - accuracy: 0.8800
512/512 [==============================] - 0s 12us/step - loss: 0.3583 - accuracy: 0.8828
Epoch 20/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3619 - accuracy: 0.9000
512/512 [==============================] - 0s 12us/step - loss: 0.3441 - accuracy: 0.8828
Epoch 21/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3267 - accuracy: 0.8900
512/512 [==============================] - 0s 10us/step - loss: 0.3088 - accuracy: 0.8887
Epoch 22/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3909 - accuracy: 0.8600
512/512 [==============================] - 0s 10us/step - loss: 0.3224 - accuracy: 0.8867
Epoch 23/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2702 - accuracy: 0.8800
512/512 [==============================] - 0s 12us/step - loss: 0.3005 - accuracy: 0.8867
Epoch 24/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2278 - accuracy: 0.9400
512/512 [==============================] - 0s 12us/step - loss: 0.3099 - accuracy: 0.8867
Epoch 25/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2982 - accuracy: 0.8800
512/512 [==============================] - 0s 12us/step - loss: 0.2870 - accuracy: 0.9004
Epoch 26/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3286 - accuracy: 0.8900
512/512 [==============================] - 0s 10us/step - loss: 0.2929 - accuracy: 0.9023
Epoch 27/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2846 - accuracy: 0.8500
512/512 [==============================] - 0s 10us/step - loss: 0.3011 - accuracy: 0.8789
Epoch 28/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2839 - accuracy: 0.9100
512/512 [==============================] - 0s 10us/step - loss: 0.3514 - accuracy: 0.8730
Epoch 29/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2761 - accuracy: 0.9000
512/512 [==============================] - 0s 12us/step - loss: 0.2703 - accuracy: 0.9004
Epoch 30/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2649 - accuracy: 0.8900
512/512 [==============================] - 0s 10us/step - loss: 0.2615 - accuracy: 0.9004
Epoch 31/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3413 - accuracy: 0.8300
512/512 [==============================] - 0s 10us/step - loss: 0.3027 - accuracy: 0.8770
Epoch 32/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2581 - accuracy: 0.9100
512/512 [==============================] - 0s 10us/step - loss: 0.2817 - accuracy: 0.9062
Epoch 33/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2217 - accuracy: 0.9500
512/512 [==============================] - 0s 10us/step - loss: 0.2684 - accuracy: 0.9004
Epoch 34/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3024 - accuracy: 0.8900
512/512 [==============================] - 0s 12us/step - loss: 0.2536 - accuracy: 0.9141
Epoch 35/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1873 - accuracy: 0.9600
512/512 [==============================] - 0s 10us/step - loss: 0.2619 - accuracy: 0.9062
Epoch 36/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2481 - accuracy: 0.9200
512/512 [==============================] - 0s 12us/step - loss: 0.2587 - accuracy: 0.9062
Epoch 37/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2653 - accuracy: 0.9300
512/512 [==============================] - 0s 12us/step - loss: 0.2674 - accuracy: 0.9082
Epoch 38/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2123 - accuracy: 0.9300
512/512 [==============================] - 0s 12us/step - loss: 0.2543 - accuracy: 0.9023
Epoch 39/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2453 - accuracy: 0.8900
512/512 [==============================] - 0s 12us/step - loss: 0.2569 - accuracy: 0.9062
Epoch 40/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2359 - accuracy: 0.9000
512/512 [==============================] - 0s 10us/step - loss: 0.2531 - accuracy: 0.9082
Epoch 41/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2955 - accuracy: 0.8900
512/512 [==============================] - 0s 10us/step - loss: 0.2624 - accuracy: 0.8984
Epoch 42/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2662 - accuracy: 0.9000
512/512 [==============================] - 0s 10us/step - loss: 0.2644 - accuracy: 0.9062
Epoch 43/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2574 - accuracy: 0.9200
512/512 [==============================] - 0s 12us/step - loss: 0.2528 - accuracy: 0.9023
Epoch 44/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1744 - accuracy: 0.9400
512/512 [==============================] - 0s 10us/step - loss: 0.2520 - accuracy: 0.9141
Epoch 45/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2471 - accuracy: 0.8900
512/512 [==============================] - 0s 12us/step - loss: 0.2268 - accuracy: 0.9199
Epoch 46/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2373 - accuracy: 0.9200
512/512 [==============================] - 0s 12us/step - loss: 0.2374 - accuracy: 0.9141
Epoch 47/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2226 - accuracy: 0.9100
512/512 [==============================] - 0s 14us/step - loss: 0.2387 - accuracy: 0.9102
Epoch 48/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1496 - accuracy: 0.9500
512/512 [==============================] - 0s 14us/step - loss: 0.2307 - accuracy: 0.9102
Epoch 49/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2714 - accuracy: 0.9000
512/512 [==============================] - 0s 10us/step - loss: 0.2432 - accuracy: 0.9004
Epoch 50/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2871 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.2661 - accuracy: 0.9004
Epoch 51/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2563 - accuracy: 0.9100
512/512 [==============================] - 0s 0us/step - loss: 0.2379 - accuracy: 0.9004
Epoch 52/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2349 - accuracy: 0.9400
512/512 [==============================] - 0s 31us/step - loss: 0.2437 - accuracy: 0.9062
Epoch 53/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2043 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.2468 - accuracy: 0.9082
Epoch 54/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1863 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.2398 - accuracy: 0.9062
Epoch 55/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2120 - accuracy: 0.9300
512/512 [==============================] - 0s 37us/step - loss: 0.2383 - accuracy: 0.9121
Epoch 56/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2640 - accuracy: 0.9000
512/512 [==============================] - 0s 12us/step - loss: 0.2456 - accuracy: 0.9004
Epoch 57/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0910 - accuracy: 0.9800
512/512 [==============================] - 0s 12us/step - loss: 0.2470 - accuracy: 0.9082
Epoch 58/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2988 - accuracy: 0.9000
512/512 [==============================] - 0s 10us/step - loss: 0.2438 - accuracy: 0.9121
Epoch 59/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1811 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.2436 - accuracy: 0.9043
Epoch 60/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2912 - accuracy: 0.9200
512/512 [==============================] - 0s 0us/step - loss: 0.2500 - accuracy: 0.9043
Epoch 61/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2384 - accuracy: 0.9200
512/512 [==============================] - 0s 31us/step - loss: 0.2297 - accuracy: 0.9062
Epoch 62/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2345 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.2413 - accuracy: 0.9043
Epoch 63/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2266 - accuracy: 0.9300
512/512 [==============================] - 0s 0us/step - loss: 0.2305 - accuracy: 0.9102
Epoch 64/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2534 - accuracy: 0.9000
512/512 [==============================] - 0s 30us/step - loss: 0.2418 - accuracy: 0.9023
Epoch 65/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2277 - accuracy: 0.9200
512/512 [==============================] - 0s 0us/step - loss: 0.2251 - accuracy: 0.9082
Epoch 66/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1863 - accuracy: 0.9400
512/512 [==============================] - 0s 31us/step - loss: 0.2176 - accuracy: 0.9238
Epoch 67/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3019 - accuracy: 0.8500
512/512 [==============================] - 0s 0us/step - loss: 0.2346 - accuracy: 0.8984
Epoch 68/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2276 - accuracy: 0.8900
512/512 [==============================] - 0s 0us/step - loss: 0.2226 - accuracy: 0.9121
Epoch 69/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2602 - accuracy: 0.9100
512/512 [==============================] - 0s 35us/step - loss: 0.2116 - accuracy: 0.9199
Epoch 70/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2697 - accuracy: 0.8700
512/512 [==============================] - 0s 2us/step - loss: 0.2365 - accuracy: 0.9082
Epoch 71/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2466 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.2152 - accuracy: 0.9141
Epoch 72/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2433 - accuracy: 0.8900
512/512 [==============================] - 0s 31us/step - loss: 0.2332 - accuracy: 0.9004
Epoch 73/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2539 - accuracy: 0.8900
512/512 [==============================] - 0s 0us/step - loss: 0.2129 - accuracy: 0.9141
Epoch 74/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1959 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.2160 - accuracy: 0.9062
Epoch 75/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2643 - accuracy: 0.8900
512/512 [==============================] - 0s 30us/step - loss: 0.2002 - accuracy: 0.9258
Epoch 76/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2355 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.2271 - accuracy: 0.9121
Epoch 77/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1761 - accuracy: 0.9300
512/512 [==============================] - 0s 0us/step - loss: 0.2158 - accuracy: 0.9180
Epoch 78/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2240 - accuracy: 0.9100
512/512 [==============================] - 0s 38us/step - loss: 0.2248 - accuracy: 0.9180
Epoch 79/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1798 - accuracy: 0.9300
512/512 [==============================] - 0s 12us/step - loss: 0.2086 - accuracy: 0.9199
Epoch 80/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2010 - accuracy: 0.9500
512/512 [==============================] - 0s 11us/step - loss: 0.2263 - accuracy: 0.9102
Epoch 81/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1790 - accuracy: 0.9100
512/512 [==============================] - 0s 6us/step - loss: 0.2139 - accuracy: 0.9219
Epoch 82/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2483 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.1891 - accuracy: 0.9219
Epoch 83/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2720 - accuracy: 0.8800
512/512 [==============================] - 0s 0us/step - loss: 0.2360 - accuracy: 0.9062
Epoch 84/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2868 - accuracy: 0.8800
512/512 [==============================] - 0s 31us/step - loss: 0.2178 - accuracy: 0.9121
Epoch 85/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2401 - accuracy: 0.9100
512/512 [==============================] - 0s 0us/step - loss: 0.2220 - accuracy: 0.9180
Epoch 86/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2256 - accuracy: 0.8900
512/512 [==============================] - 0s 31us/step - loss: 0.2491 - accuracy: 0.8965
Epoch 87/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1969 - accuracy: 0.9100
512/512 [==============================] - 0s 0us/step - loss: 0.2062 - accuracy: 0.9199
Epoch 88/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1359 - accuracy: 0.9600
512/512 [==============================] - 0s 0us/step - loss: 0.2055 - accuracy: 0.9121
Epoch 89/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2375 - accuracy: 0.9000
512/512 [==============================] - 0s 33us/step - loss: 0.2394 - accuracy: 0.9062
Epoch 90/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1911 - accuracy: 0.9400
512/512 [==============================] - 0s 10us/step - loss: 0.2208 - accuracy: 0.9180
Epoch 91/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2361 - accuracy: 0.9300
512/512 [==============================] - 0s 12us/step - loss: 0.2195 - accuracy: 0.9141
Epoch 92/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1827 - accuracy: 0.9200
512/512 [==============================] - 0s 10us/step - loss: 0.2149 - accuracy: 0.9043
Epoch 93/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2627 - accuracy: 0.9100
512/512 [==============================] - 0s 0us/step - loss: 0.2138 - accuracy: 0.9219
Epoch 94/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2419 - accuracy: 0.8900
512/512 [==============================] - 0s 0us/step - loss: 0.2119 - accuracy: 0.9141
Epoch 95/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2565 - accuracy: 0.9000
512/512 [==============================] - 0s 31us/step - loss: 0.2107 - accuracy: 0.9199
Epoch 96/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1815 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.2033 - accuracy: 0.9238
Epoch 97/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2950 - accuracy: 0.8700
512/512 [==============================] - 0s 0us/step - loss: 0.2179 - accuracy: 0.9219
Epoch 98/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1916 - accuracy: 0.9300
512/512 [==============================] - 0s 31us/step - loss: 0.2113 - accuracy: 0.9160
Epoch 99/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1809 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.2268 - accuracy: 0.9023
Epoch 100/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1934 - accuracy: 0.9200
512/512 [==============================] - 0s 0us/step - loss: 0.2383 - accuracy: 0.9062
Epoch 101/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2200 - accuracy: 0.9100
512/512 [==============================] - 0s 30us/step - loss: 0.1886 - accuracy: 0.9258
Epoch 102/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1955 - accuracy: 0.9400
512/512 [==============================] - 0s 21us/step - loss: 0.2069 - accuracy: 0.9141
Epoch 103/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2165 - accuracy: 0.8900
512/512 [==============================] - 0s 11us/step - loss: 0.1997 - accuracy: 0.9238
Epoch 104/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2493 - accuracy: 0.9000
512/512 [==============================] - 0s 10us/step - loss: 0.1953 - accuracy: 0.9199
Epoch 105/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2730 - accuracy: 0.8700
512/512 [==============================] - 0s 10us/step - loss: 0.2026 - accuracy: 0.9121
Epoch 106/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1370 - accuracy: 0.9500
512/512 [==============================] - 0s 12us/step - loss: 0.2115 - accuracy: 0.9160
Epoch 107/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2365 - accuracy: 0.8900
512/512 [==============================] - 0s 10us/step - loss: 0.1923 - accuracy: 0.9160
Epoch 108/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2801 - accuracy: 0.9200
512/512 [==============================] - 0s 10us/step - loss: 0.2100 - accuracy: 0.9141
Epoch 109/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2113 - accuracy: 0.9200
512/512 [==============================] - 0s 12us/step - loss: 0.1962 - accuracy: 0.9238
Epoch 110/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2010 - accuracy: 0.9100
512/512 [==============================] - 0s 9us/step - loss: 0.2105 - accuracy: 0.9180
Epoch 111/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2292 - accuracy: 0.9100
512/512 [==============================] - 0s 0us/step - loss: 0.1933 - accuracy: 0.9277
Epoch 112/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1476 - accuracy: 0.9500
512/512 [==============================] - 0s 0us/step - loss: 0.2123 - accuracy: 0.9258
Epoch 113/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2376 - accuracy: 0.9200
512/512 [==============================] - 0s 41us/step - loss: 0.1907 - accuracy: 0.9258
Epoch 114/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2809 - accuracy: 0.9000
512/512 [==============================] - 0s 12us/step - loss: 0.2168 - accuracy: 0.9219
Epoch 115/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2442 - accuracy: 0.9200
512/512 [==============================] - 0s 8us/step - loss: 0.2141 - accuracy: 0.9160
Epoch 116/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1961 - accuracy: 0.8900
512/512 [==============================] - 0s 0us/step - loss: 0.1975 - accuracy: 0.9160
Epoch 117/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2108 - accuracy: 0.8900
512/512 [==============================] - 0s 0us/step - loss: 0.1862 - accuracy: 0.9160
Epoch 118/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1943 - accuracy: 0.9200
512/512 [==============================] - 0s 31us/step - loss: 0.1968 - accuracy: 0.9121
Epoch 119/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1715 - accuracy: 0.9300
512/512 [==============================] - 0s 0us/step - loss: 0.2019 - accuracy: 0.9160
Epoch 120/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2300 - accuracy: 0.9000
512/512 [==============================] - 0s 31us/step - loss: 0.2051 - accuracy: 0.9121
Epoch 121/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2384 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.2189 - accuracy: 0.9141
Epoch 122/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2564 - accuracy: 0.8700
512/512 [==============================] - 0s 0us/step - loss: 0.1958 - accuracy: 0.9180
Epoch 123/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2271 - accuracy: 0.9000
512/512 [==============================] - 0s 39us/step - loss: 0.2011 - accuracy: 0.9180
Epoch 124/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2316 - accuracy: 0.9000
512/512 [==============================] - 0s 10us/step - loss: 0.1937 - accuracy: 0.9199
Epoch 125/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1543 - accuracy: 0.9200
512/512 [==============================] - 0s 10us/step - loss: 0.1924 - accuracy: 0.9199
Epoch 126/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1946 - accuracy: 0.9200
512/512 [==============================] - 0s 8us/step - loss: 0.1913 - accuracy: 0.9238
Epoch 127/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2067 - accuracy: 0.9000
512/512 [==============================] - 0s 0us/step - loss: 0.2020 - accuracy: 0.9180
Epoch 128/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1460 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.1963 - accuracy: 0.9219
Epoch 129/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1632 - accuracy: 0.9200
512/512 [==============================] - 0s 31us/step - loss: 0.1784 - accuracy: 0.9238
Epoch 130/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2186 - accuracy: 0.9200
512/512 [==============================] - 0s 0us/step - loss: 0.2164 - accuracy: 0.9004
Epoch 131/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1570 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.1997 - accuracy: 0.9277
Epoch 132/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1800 - accuracy: 0.9100
512/512 [==============================] - 0s 41us/step - loss: 0.1928 - accuracy: 0.9160
Epoch 133/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1728 - accuracy: 0.9300
512/512 [==============================] - 0s 12us/step - loss: 0.1950 - accuracy: 0.9238
Epoch 134/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1952 - accuracy: 0.9100
512/512 [==============================] - 0s 12us/step - loss: 0.2048 - accuracy: 0.9062
Epoch 135/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1975 - accuracy: 0.8900
512/512 [==============================] - 0s 10us/step - loss: 0.2049 - accuracy: 0.9141
Epoch 136/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2896 - accuracy: 0.8700
512/512 [==============================] - 0s 10us/step - loss: 0.2095 - accuracy: 0.9199
Epoch 137/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2314 - accuracy: 0.9000
512/512 [==============================] - 0s 10us/step - loss: 0.2040 - accuracy: 0.9141
Epoch 138/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1326 - accuracy: 0.9500
512/512 [==============================] - 0s 10us/step - loss: 0.1955 - accuracy: 0.9258
Epoch 139/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2174 - accuracy: 0.9100
512/512 [==============================] - 0s 10us/step - loss: 0.2097 - accuracy: 0.9180
Epoch 140/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1364 - accuracy: 0.9700
512/512 [==============================] - 0s 12us/step - loss: 0.1833 - accuracy: 0.9316
Epoch 141/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1947 - accuracy: 0.9100
512/512 [==============================] - 0s 12us/step - loss: 0.1974 - accuracy: 0.9199
Epoch 142/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2099 - accuracy: 0.9100
512/512 [==============================] - 0s 12us/step - loss: 0.1926 - accuracy: 0.9141
Epoch 143/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1846 - accuracy: 0.9300
512/512 [==============================] - 0s 8us/step - loss: 0.1837 - accuracy: 0.9277
Epoch 144/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1557 - accuracy: 0.9300
512/512 [==============================] - 0s 0us/step - loss: 0.1821 - accuracy: 0.9277
Epoch 145/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1994 - accuracy: 0.9500
512/512 [==============================] - 0s 0us/step - loss: 0.1897 - accuracy: 0.9141
Epoch 146/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1917 - accuracy: 0.9100
512/512 [==============================] - 0s 31us/step - loss: 0.1891 - accuracy: 0.9141
Epoch 147/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1780 - accuracy: 0.9300
512/512 [==============================] - 0s 0us/step - loss: 0.1879 - accuracy: 0.9219
Epoch 148/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1685 - accuracy: 0.9200
512/512 [==============================] - 0s 0us/step - loss: 0.1810 - accuracy: 0.9121
Epoch 149/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2379 - accuracy: 0.8900
512/512 [==============================] - 0s 35us/step - loss: 0.1814 - accuracy: 0.9219
Epoch 150/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1417 - accuracy: 0.9600
512/512 [==============================] - 0s 0us/step - loss: 0.1874 - accuracy: 0.9180
Our accuracy is 87.71929824561403%

Program 3:

3.	Normalize the data before feeding the data to the model and check how the normalization change your accuracy (code given below).
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

Program Description:

1. The entire program is the same except for the step before creating a sequential model we need to normalize the data.
2. Normalization of the data changes the accuracy of the data.
3. AFter normalization when we feed the data into the model the accuracy changes to 98.24%

Program Code:

# Importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Importing data
dataset = pd.read_csv("C:/Users/Devna Chaturvedi/Desktop/ICP 8/DeepLearning_Lesson1/Breas Cancer.csv")
del dataset['Unnamed: 32']
X = dataset.iloc[:, 2:].values
y = dataset.iloc[:, 1].values
X = dataset.iloc[:, 2:].values
y = dataset.iloc[:, 1].values

# Encoding categorical data
from sklearn.preprocessing import LabelEncoder
labelencoder_X_1 = LabelEncoder()
y = labelencoder_X_1.fit_transform(y)

# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.1, random_state = 0)

#Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout
# Initialising the ANN
classifier = Sequential()
# Adding the input layer and the first hidden layer
classifier.add(Dense(output_dim=16, init='uniform', activation='relu', input_dim=30))
# Adding dropout to prevent overfitting
classifier.add(Dropout(p=0.1))
# Adding the second hidden layer
classifier.add(Dense(output_dim=16, init='uniform', activation='relu'))
# Adding dropout to prevent overfitting
classifier.add(Dropout(p=0.1))
# Adding the output layer
classifier.add(Dense(output_dim=1, init='uniform', activation='sigmoid'))
# Compiling the ANN
classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# Fitting the ANN to the Training set
classifier.fit(X_train, y_train, batch_size=100, nb_epoch=150)
# Long scroll ahead but worth
# The batch size and number of epochs have been set using trial and error. Still looking for more efficient ways. Open to suggestions.
# Predicting the Test set results
y_pred = classifier.predict(X_test)
y_pred = (y_pred > 0.5)
# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print("Our accuracy is {}%".format(((cm[0][0] + cm[1][1])/57)*100))

Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 8 - 3.py"
Using TensorFlow backend.
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 8 - 3.py:35: UserWarning: Update your `Dense` call to the Keras 2 API: `Dense(activation="relu", input_dim=30, units=16, kernel_initializer="uniform")`
  classifier.add(Dense(output_dim=16, init='uniform', activation='relu', input_dim=30))
2020-07-02 13:18:24.176381: I tensorflow/core/platform/cpu_feature_guard.cc:142] Your CPU supports instructions that this TensorFlow binary was not compiled to use: AVX AVX2
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 8 - 3.py:37: UserWarning: Update your `Dropout` call to the Keras 2 API: `Dropout(rate=0.1)`
  classifier.add(Dropout(p=0.1))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 8 - 3.py:39: UserWarning: Update your `Dense` call to the Keras 2 API: `Dense(activation="relu", units=16, kernel_initializer="uniform")`
  classifier.add(Dense(output_dim=16, init='uniform', activation='relu'))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 8 - 3.py:41: UserWarning: Update your `Dropout` call to the Keras 2 API: `Dropout(rate=0.1)`
  classifier.add(Dropout(p=0.1))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 8 - 3.py:43: UserWarning: Update your `Dense` call to the Keras 2 API: `Dense(activation="sigmoid", units=1, kernel_initializer="uniform")`
  classifier.add(Dense(output_dim=1, init='uniform', activation='sigmoid'))
C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 8 - 3.py:47: UserWarning: The `nb_epoch` argument in `fit` has been renamed `epochs`.
  classifier.fit(X_train, y_train, batch_size=100, nb_epoch=150)
Epoch 1/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6931 - accuracy: 0.5700
512/512 [==============================] - 0s 223us/step - loss: 0.6924 - accuracy: 0.6270
Epoch 2/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6909 - accuracy: 0.6600
512/512 [==============================] - 0s 30us/step - loss: 0.6902 - accuracy: 0.6289
Epoch 3/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6885 - accuracy: 0.6200
512/512 [==============================] - 0s 0us/step - loss: 0.6865 - accuracy: 0.6289
Epoch 4/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6839 - accuracy: 0.5900
512/512 [==============================] - 0s 31us/step - loss: 0.6804 - accuracy: 0.6367
Epoch 5/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6719 - accuracy: 0.6900
512/512 [==============================] - 0s 0us/step - loss: 0.6708 - accuracy: 0.6855
Epoch 6/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6611 - accuracy: 0.7600
512/512 [==============================] - 0s 35us/step - loss: 0.6552 - accuracy: 0.7773
Epoch 7/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6437 - accuracy: 0.8200
512/512 [==============================] - 0s 11us/step - loss: 0.6341 - accuracy: 0.8633
Epoch 8/150

100/512 [====>.........................] - ETA: 0s - loss: 0.6216 - accuracy: 0.8800
512/512 [==============================] - 0s 11us/step - loss: 0.6033 - accuracy: 0.9062
Epoch 9/150

100/512 [====>.........................] - ETA: 0s - loss: 0.5801 - accuracy: 0.9100
512/512 [==============================] - 0s 10us/step - loss: 0.5660 - accuracy: 0.9258
Epoch 10/150

100/512 [====>.........................] - ETA: 0s - loss: 0.5499 - accuracy: 0.9500
512/512 [==============================] - 0s 0us/step - loss: 0.5191 - accuracy: 0.9414
Epoch 11/150

100/512 [====>.........................] - ETA: 0s - loss: 0.4877 - accuracy: 0.9600
512/512 [==============================] - 0s 0us/step - loss: 0.4682 - accuracy: 0.9434
Epoch 12/150

100/512 [====>.........................] - ETA: 0s - loss: 0.4329 - accuracy: 0.9300
512/512 [==============================] - 0s 31us/step - loss: 0.4155 - accuracy: 0.9453
Epoch 13/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3713 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.3652 - accuracy: 0.9453
Epoch 14/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2963 - accuracy: 0.9600
512/512 [==============================] - 0s 35us/step - loss: 0.3209 - accuracy: 0.9453
Epoch 15/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3029 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.2879 - accuracy: 0.9453
Epoch 16/150

100/512 [====>.........................] - ETA: 0s - loss: 0.3467 - accuracy: 0.9100
512/512 [==============================] - 0s 0us/step - loss: 0.2512 - accuracy: 0.9473
Epoch 17/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2308 - accuracy: 0.9500
512/512 [==============================] - 0s 31us/step - loss: 0.2231 - accuracy: 0.9492
Epoch 18/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1913 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.2002 - accuracy: 0.9531
Epoch 19/150

100/512 [====>.........................] - ETA: 0s - loss: 0.2458 - accuracy: 0.9300
512/512 [==============================] - 0s 31us/step - loss: 0.1833 - accuracy: 0.9570
Epoch 20/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1848 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.1629 - accuracy: 0.9629
Epoch 21/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1058 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.1495 - accuracy: 0.9648
Epoch 22/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1913 - accuracy: 0.9500
512/512 [==============================] - 0s 0us/step - loss: 0.1404 - accuracy: 0.9668
Epoch 23/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1593 - accuracy: 0.9400
512/512 [==============================] - 0s 0us/step - loss: 0.1305 - accuracy: 0.9668
Epoch 24/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1202 - accuracy: 0.9700
512/512 [==============================] - 0s 31us/step - loss: 0.1229 - accuracy: 0.9688
Epoch 25/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1298 - accuracy: 0.9600
512/512 [==============================] - 0s 0us/step - loss: 0.1155 - accuracy: 0.9746
Epoch 26/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1508 - accuracy: 0.9400
512/512 [==============================] - 0s 30us/step - loss: 0.1076 - accuracy: 0.9707
Epoch 27/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1256 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.1055 - accuracy: 0.9766
Epoch 28/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0786 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.1015 - accuracy: 0.9785
Epoch 29/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1465 - accuracy: 0.9600
512/512 [==============================] - 0s 36us/step - loss: 0.0955 - accuracy: 0.9785
Epoch 30/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1018 - accuracy: 0.9600
512/512 [==============================] - 0s 12us/step - loss: 0.0934 - accuracy: 0.9785
Epoch 31/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1505 - accuracy: 0.9600
512/512 [==============================] - 0s 10us/step - loss: 0.0915 - accuracy: 0.9785
Epoch 32/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1009 - accuracy: 0.9800
512/512 [==============================] - 0s 12us/step - loss: 0.0883 - accuracy: 0.9805
Epoch 33/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1547 - accuracy: 0.9500
512/512 [==============================] - 0s 12us/step - loss: 0.0868 - accuracy: 0.9785
Epoch 34/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0458 - accuracy: 1.0000
512/512 [==============================] - 0s 12us/step - loss: 0.0808 - accuracy: 0.9824
Epoch 35/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0590 - accuracy: 0.9900
512/512 [==============================] - 0s 10us/step - loss: 0.0782 - accuracy: 0.9805
Epoch 36/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0429 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0771 - accuracy: 0.9824
Epoch 37/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0894 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0797 - accuracy: 0.9844
Epoch 38/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0672 - accuracy: 0.9800
512/512 [==============================] - 0s 31us/step - loss: 0.0745 - accuracy: 0.9805
Epoch 39/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1084 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.0705 - accuracy: 0.9824
Epoch 40/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0927 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0743 - accuracy: 0.9844
Epoch 41/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0658 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0714 - accuracy: 0.9844
Epoch 42/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0709 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0703 - accuracy: 0.9824
Epoch 43/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0753 - accuracy: 0.9800
512/512 [==============================] - 0s 30us/step - loss: 0.0711 - accuracy: 0.9863
Epoch 44/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0413 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0710 - accuracy: 0.9824
Epoch 45/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0247 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0667 - accuracy: 0.9863
Epoch 46/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0547 - accuracy: 0.9900
512/512 [==============================] - 0s 39us/step - loss: 0.0675 - accuracy: 0.9824
Epoch 47/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0472 - accuracy: 0.9900
512/512 [==============================] - 0s 11us/step - loss: 0.0696 - accuracy: 0.9844
Epoch 48/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0531 - accuracy: 0.9900
512/512 [==============================] - 0s 10us/step - loss: 0.0680 - accuracy: 0.9844
Epoch 49/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0510 - accuracy: 0.9900
512/512 [==============================] - 0s 12us/step - loss: 0.0628 - accuracy: 0.9863
Epoch 50/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0364 - accuracy: 1.0000
512/512 [==============================] - 0s 12us/step - loss: 0.0661 - accuracy: 0.9844
Epoch 51/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0739 - accuracy: 0.9900
512/512 [==============================] - 0s 10us/step - loss: 0.0643 - accuracy: 0.9844
Epoch 52/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0281 - accuracy: 1.0000
512/512 [==============================] - 0s 7us/step - loss: 0.0636 - accuracy: 0.9844
Epoch 53/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1117 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.0619 - accuracy: 0.9863
Epoch 54/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0551 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0601 - accuracy: 0.9844
Epoch 55/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0499 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0607 - accuracy: 0.9863
Epoch 56/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0530 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.0612 - accuracy: 0.9824
Epoch 57/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0848 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0625 - accuracy: 0.9844
Epoch 58/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0552 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0613 - accuracy: 0.9844
Epoch 59/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0824 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.0614 - accuracy: 0.9844
Epoch 60/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0367 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0612 - accuracy: 0.9844
Epoch 61/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0584 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0579 - accuracy: 0.9844
Epoch 62/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0801 - accuracy: 0.9700
512/512 [==============================] - 0s 33us/step - loss: 0.0591 - accuracy: 0.9844
Epoch 63/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0444 - accuracy: 0.9800
512/512 [==============================] - 0s 11us/step - loss: 0.0599 - accuracy: 0.9805
Epoch 64/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0299 - accuracy: 0.9900
512/512 [==============================] - 0s 10us/step - loss: 0.0564 - accuracy: 0.9844
Epoch 65/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0394 - accuracy: 0.9900
512/512 [==============================] - 0s 10us/step - loss: 0.0555 - accuracy: 0.9844
Epoch 66/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0561 - accuracy: 0.9900
512/512 [==============================] - 0s 12us/step - loss: 0.0567 - accuracy: 0.9844
Epoch 67/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0666 - accuracy: 0.9700
512/512 [==============================] - 0s 12us/step - loss: 0.0554 - accuracy: 0.9844
Epoch 68/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0750 - accuracy: 0.9800
512/512 [==============================] - 0s 12us/step - loss: 0.0533 - accuracy: 0.9844
Epoch 69/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0783 - accuracy: 0.9700
512/512 [==============================] - 0s 2us/step - loss: 0.0542 - accuracy: 0.9863
Epoch 70/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1010 - accuracy: 0.9600
512/512 [==============================] - 0s 0us/step - loss: 0.0603 - accuracy: 0.9844
Epoch 71/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0564 - accuracy: 0.9700
512/512 [==============================] - 0s 31us/step - loss: 0.0553 - accuracy: 0.9844
Epoch 72/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0254 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0558 - accuracy: 0.9844
Epoch 73/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0452 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0541 - accuracy: 0.9844
Epoch 74/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0415 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0531 - accuracy: 0.9863
Epoch 75/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0645 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0565 - accuracy: 0.9824
Epoch 76/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0525 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0557 - accuracy: 0.9844
Epoch 77/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0249 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0532 - accuracy: 0.9863
Epoch 78/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0359 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0520 - accuracy: 0.9844
Epoch 79/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1396 - accuracy: 0.9500
512/512 [==============================] - 0s 33us/step - loss: 0.0522 - accuracy: 0.9844
Epoch 80/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0654 - accuracy: 0.9700
512/512 [==============================] - 0s 4us/step - loss: 0.0497 - accuracy: 0.9883
Epoch 81/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0364 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0484 - accuracy: 0.9883
Epoch 82/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0539 - accuracy: 0.9700
512/512 [==============================] - 0s 31us/step - loss: 0.0489 - accuracy: 0.9883
Epoch 83/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0286 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0480 - accuracy: 0.9863
Epoch 84/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0127 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0509 - accuracy: 0.9863
Epoch 85/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0144 - accuracy: 1.0000
512/512 [==============================] - 0s 31us/step - loss: 0.0511 - accuracy: 0.9883
Epoch 86/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0248 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0498 - accuracy: 0.9883
Epoch 87/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0444 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0495 - accuracy: 0.9883
Epoch 88/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0542 - accuracy: 0.9800
512/512 [==============================] - 0s 39us/step - loss: 0.0506 - accuracy: 0.9883
Epoch 89/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1076 - accuracy: 0.9700
512/512 [==============================] - 0s 10us/step - loss: 0.0471 - accuracy: 0.9883
Epoch 90/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0252 - accuracy: 0.9900
512/512 [==============================] - 0s 11us/step - loss: 0.0504 - accuracy: 0.9883
Epoch 91/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0507 - accuracy: 0.9900
512/512 [==============================] - 0s 8us/step - loss: 0.0498 - accuracy: 0.9883
Epoch 92/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0235 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0476 - accuracy: 0.9902
Epoch 93/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0240 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0491 - accuracy: 0.9902
Epoch 94/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0834 - accuracy: 0.9800
512/512 [==============================] - 0s 31us/step - loss: 0.0467 - accuracy: 0.9883
Epoch 95/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0572 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0472 - accuracy: 0.9883
Epoch 96/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0192 - accuracy: 1.0000
512/512 [==============================] - 0s 31us/step - loss: 0.0475 - accuracy: 0.9883
Epoch 97/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0235 - accuracy: 0.9900
512/512 [==============================] - 0s 2us/step - loss: 0.0465 - accuracy: 0.9883
Epoch 98/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0293 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0458 - accuracy: 0.9902
Epoch 99/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1141 - accuracy: 0.9700
512/512 [==============================] - 0s 31us/step - loss: 0.0469 - accuracy: 0.9883
Epoch 100/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0259 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0478 - accuracy: 0.9883
Epoch 101/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0474 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0467 - accuracy: 0.9902
Epoch 102/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0127 - accuracy: 1.0000
512/512 [==============================] - 0s 30us/step - loss: 0.0428 - accuracy: 0.9902
Epoch 103/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0935 - accuracy: 0.9700
512/512 [==============================] - 0s 0us/step - loss: 0.0478 - accuracy: 0.9863
Epoch 104/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0730 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0464 - accuracy: 0.9863
Epoch 105/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0187 - accuracy: 1.0000
512/512 [==============================] - 0s 38us/step - loss: 0.0451 - accuracy: 0.9902
Epoch 106/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0453 - accuracy: 0.9900
512/512 [==============================] - 0s 12us/step - loss: 0.0450 - accuracy: 0.9902
Epoch 107/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0634 - accuracy: 0.9800
512/512 [==============================] - 0s 12us/step - loss: 0.0478 - accuracy: 0.9883
Epoch 108/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0383 - accuracy: 0.9900
512/512 [==============================] - 0s 6us/step - loss: 0.0466 - accuracy: 0.9863
Epoch 109/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0578 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0416 - accuracy: 0.9883
Epoch 110/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0730 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0424 - accuracy: 0.9863
Epoch 111/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0812 - accuracy: 0.9700
512/512 [==============================] - 0s 31us/step - loss: 0.0464 - accuracy: 0.9863
Epoch 112/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0172 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0473 - accuracy: 0.9883
Epoch 113/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0222 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0447 - accuracy: 0.9883
Epoch 114/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0912 - accuracy: 0.9800
512/512 [==============================] - 0s 31us/step - loss: 0.0441 - accuracy: 0.9902
Epoch 115/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0256 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0421 - accuracy: 0.9902
Epoch 116/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0335 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0479 - accuracy: 0.9883
Epoch 117/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0186 - accuracy: 1.0000
512/512 [==============================] - 0s 10us/step - loss: 0.0398 - accuracy: 0.9902
Epoch 118/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0464 - accuracy: 0.9900
512/512 [==============================] - 0s 12us/step - loss: 0.0411 - accuracy: 0.9902
Epoch 119/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0374 - accuracy: 0.9900
512/512 [==============================] - 0s 11us/step - loss: 0.0452 - accuracy: 0.9844
Epoch 120/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0756 - accuracy: 0.9700
512/512 [==============================] - 0s 4us/step - loss: 0.0439 - accuracy: 0.9883
Epoch 121/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0703 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0428 - accuracy: 0.9922
Epoch 122/150

100/512 [====>.........................] - ETA: 0s - loss: 0.1023 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0439 - accuracy: 0.9902
Epoch 123/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0622 - accuracy: 0.9800
512/512 [==============================] - 0s 10us/step - loss: 0.0388 - accuracy: 0.9902
Epoch 124/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0166 - accuracy: 1.0000
512/512 [==============================] - 0s 12us/step - loss: 0.0448 - accuracy: 0.9883
Epoch 125/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0382 - accuracy: 0.9900
512/512 [==============================] - 0s 12us/step - loss: 0.0449 - accuracy: 0.9922
Epoch 126/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0593 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0375 - accuracy: 0.9883
Epoch 127/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0165 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0430 - accuracy: 0.9902
Epoch 128/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0895 - accuracy: 0.9700
512/512 [==============================] - 0s 31us/step - loss: 0.0431 - accuracy: 0.9863
Epoch 129/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0420 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0487 - accuracy: 0.9883
Epoch 130/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0116 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0428 - accuracy: 0.9883
Epoch 131/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0126 - accuracy: 1.0000
512/512 [==============================] - 0s 31us/step - loss: 0.0392 - accuracy: 0.9902
Epoch 132/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0629 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0408 - accuracy: 0.9902
Epoch 133/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0564 - accuracy: 0.9800
512/512 [==============================] - 0s 31us/step - loss: 0.0417 - accuracy: 0.9883
Epoch 134/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0694 - accuracy: 0.9800
512/512 [==============================] - 0s 12us/step - loss: 0.0418 - accuracy: 0.9902
Epoch 135/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0207 - accuracy: 1.0000
512/512 [==============================] - 0s 11us/step - loss: 0.0410 - accuracy: 0.9922
Epoch 136/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0560 - accuracy: 0.9800
512/512 [==============================] - 0s 12us/step - loss: 0.0381 - accuracy: 0.9902
Epoch 137/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0244 - accuracy: 1.0000
512/512 [==============================] - 0s 2us/step - loss: 0.0396 - accuracy: 0.9922
Epoch 138/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0103 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0366 - accuracy: 0.9922
Epoch 139/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0573 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0432 - accuracy: 0.9883
Epoch 140/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0609 - accuracy: 0.9900
512/512 [==============================] - 0s 10us/step - loss: 0.0398 - accuracy: 0.9922
Epoch 141/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0538 - accuracy: 0.9800
512/512 [==============================] - 0s 12us/step - loss: 0.0404 - accuracy: 0.9883
Epoch 142/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0553 - accuracy: 0.9900
512/512 [==============================] - 0s 12us/step - loss: 0.0384 - accuracy: 0.9902
Epoch 143/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0645 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0333 - accuracy: 0.9922
Epoch 144/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0593 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0377 - accuracy: 0.9922
Epoch 145/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0110 - accuracy: 1.0000
512/512 [==============================] - 0s 31us/step - loss: 0.0377 - accuracy: 0.9922
Epoch 146/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0149 - accuracy: 1.0000
512/512 [==============================] - 0s 0us/step - loss: 0.0351 - accuracy: 0.9922
Epoch 147/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0475 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0393 - accuracy: 0.9922
Epoch 148/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0518 - accuracy: 0.9900
512/512 [==============================] - 0s 31us/step - loss: 0.0383 - accuracy: 0.9922
Epoch 149/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0667 - accuracy: 0.9800
512/512 [==============================] - 0s 0us/step - loss: 0.0395 - accuracy: 0.9922
Epoch 150/150

100/512 [====>.........................] - ETA: 0s - loss: 0.0555 - accuracy: 0.9900
512/512 [==============================] - 0s 0us/step - loss: 0.0383 - accuracy: 0.9922
Our accuracy is 98.24561403508771%

Process finished with exit code 0
