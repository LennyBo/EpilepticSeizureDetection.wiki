# Epileptic seizure detection using wearable devices

## Introduction

Epileptic seizures are hard to analyze or predict before they happen. The standard procedure to detect a seizure is to send the patient to a ICU where they are hooked up to a number of EEG Sensors and have an expert look at the graphs.
Epileptic seizures can be a hassle for patients as they can be totally disabling making certain activities like driving a car impossible/dangerous.

### State of the art

Nasseri, M., Pal Attia, T., Joseph, B. et al. Ambulatory seizure forecasting with a wrist-worn device using long-short term memory deep learning. Sci Rep 11, 21935 (2021). 

https://doi.org/10.1038/s41598-021-01449-2

Multimodal wrist-worn devices for seizure detection and advancing research: Focus on the Empatica wristbands

https://www.sciencedirect.com/science/article/pii/S0920121118305849




## The data has been gathered Epilepsy Foundation situated in Australia.

### Details
The data is from 9 patients though there are more patients in the dataset. 1 of the patients has been monitored inside a ICU for a more accurate labeling.
The there are several devices used but our project is specifically aimed at the Emphatic E4, and no test have been conducted with the byte flies or others wearable devices.

The Emphatic E4 has 5 channels: 
 - Acc X, Y,Z
 - Blood Volume Pulse (BVP)
 - Electrodermal activity (EDA)
 - Heart rate (HR)
 - Peripheral skin temperature (TEMP)


Here is a graph illustrating these channels:

![Figure 1](Signalexample.png)

This a graph that is 30 seconds long. The x-axis is a timestamp in milliseconds.

### Problems with the dataset
There are holes in the set. Although this hasn't been confirmed may be because that sometimes the watch gets taken off or other events.

### Missing labels
There are some miss labeled seizures. For example, patient MSEL_00172 has 2 labels (seizures) after stop time of the patient.
Another concern is what happens when the patient is sleeping? Does a seizure wake the patient up, so he/she can label that seizure? If not, that sort of miss labeling is a big problem for a deep learning model like we are doing here.

# The model
For the model, we use a Sequential keras model. Here is a visualization of the model:
![](model.png)

As you can see, we have a sigmoid output neuron as we have to predict either 1 or 0.

As for the input layer, it can change depending on the segment size we feed it. If we get 30 second segments, there would be more than with 5 seconds for example.

# Depedencies

* Tensorflow 
  * needs Cuda and CDUNN installed on the machine aswell as the binaries added to the PATH of the machine.
  * Installation guide [CUDNN](https://www.tensorflow.org/install/gpu)
* Python dependencies
  * pandas
  * matplotlib
  * tensorflow
  * numpy
  * sklearn


# The consts file

This file regroups a number of constants that can be tweaked for to make runs.

The constants:
 - CHANNELS
   - An array of all channels we want to load for the training.
   - A channel needs the name of the channel and the exact channel to load
 - PREDICTION_LENGHT
   - The length of a segment in seconds
   - Each segment will have the same length
 - OFFSET
   - A start offset in seconds
   - Will make it, so we don't take a segment before offset (before 10 seconds after start for example)
 - WINDOW_SIZE
   - Is an iteration step in seconds for negative segments
   - Example: first negative segment is at 10s second will be at 20s if WINDOW_SIZE = 10s
- POSITIVE_EXTRACT_INTERVAL
   - While looping over the duration of a seizure, this is the jump in seconds
- POSITIVE_EXTRACT_END_OFFSET
   - And end offset that stops the loop from getting too close to the end of a seizure
- trainPatients
   - Array of all the train patients
- validationPatients
   - Array of all the validation patients
- testPatient
   - Name of the test patient

# The data parser
The most work of this project went into writing the parser. The parser has 2 main classes. One is the channel class that represents 1 channel and the patient class that represents an entire patient class with all its channels. The specific channels is defined in the consts file.

It is important to know that there are 2 ways to look at time in the project. By default, the dataset uses timestamps in milliseconds. The problem with this is that it makes it almost unreadable for us humans, so I created my own way of looking at time. My way starts a 0 seconds and is a time delta in seconds since start. There are 2 functions that bridge from the 2 time representation


```Python
def fromS2TS(self, s):
 '''
 :param s: A value in seconds
 :return: The Timestamp inside this segment
 '''
 return (s * 1000) + self.startTime

def fromTS2S(self, TS):
 '''
 :param s: A TimeStamp in ms
 :return: The amount of time since start in seconds
 '''
 return (TS - self.startTime) / 1000
```

Warning: ```fromS2TS(start,stop)``` does not give a timedelta since start but the actual timestamp inside the dataset.

## Channel
The channel class will init itself by loading the metadata. The metadata contains information which tells where to find timestamps inside the.parquet files. The init creates new columns too like segments.stopTime which is just segments.startTime + segments.duration

Here is an extract of the metadata we save inside a channel class:

![](MetadataDFExample.PNG)

As seen, there is information on each parquet file and to what timestamp that file corresponds to. The metadata from the default dataset does have a lot of unnecessary information that is dropped early on.

When we want to get a segment that spans over several parquet files, we get all the files that segments intersects with, load all the data by joining dataframes and cut the segment out to return the requested segment.

When extracting segments from a channel, each function will return None if there is missing data. So always check the output and handle that case.

### Warning

There is a rare bug that happens with very specific conditions.
Here is a schema showing when that happens:

![](MissingDataBug.PNG)

If stopTime of the requested timestamp is inside missing data, there will still be a dataframe returned but with missing data. I account for this bug in the patient class by checking the count to an expected count before validating the dataframe.

## Usage

Create a channel by inputting the information of that channel.
Make sure to update the **consts.DATA_LOC** constant to the location of the data.
After that, simply call functions:

```Python
c = channel("MSEL_00172", r"Empatica-BVP", r"BVP")
df = c.getData(c.fromS2TS(10))
```

df will be equal to a data segment of that channel that ends at 10 seconds + startTime and starts at stopTime - consts.PREDICTION_LENGTH

In this case, we use ```Python c.fromS2TS(10) ``` to get the timestamp 10 seconds into the channel startTime


## Patient
The patient class will load all channels and also the labels of that patient. Like the channel class, a lot of the data inside the csv is useless so these columns are dropped. 

Here is an extract of the labels df:

![](labelsDFExample.PNG)

Each label has a start stop. In other words, a seizure has a duration. Keep this in mind as this is important later on.

### Usage
Create a patient with his name. Then call functions. All functions are documented with comments.

```Python
p = patient("MSEL_00172")
arrayTuples = p.getNegativesN(4)
data, target = arrayTuples[0]
print(data)
```

In this example, we get 4 negative segments. Take the first one and unzip it and print the data.

## Complete example on how to extract segments

To extract a segments, there needs to be a call on patient.getPositiveSegments() like following:

```Python
import patient as p
from matplotlib import pyplot as plt

pt = p.patient("MSEL_00172")

tab = pt.getPositiveSegments() + pt.getNegativesN(1) 
posDF,_ = tab[0]
negDF,_ = tab[-1]

posDF.plot(subplots=True,title="Positive")
negDF.plot(subplots=True,title="Negative")

plt.show()
```

This code gets all positive segments of patient MSEL_00172, and one negative one. The dataframe of the first segment (a positive one) is taken and the last segment of the array which is the negative one.

Each dataframe is then ploted using matplotlib

### Positve segment:
![](positiveSegExample60s.PNG)

### Negative segment:
![](negativeSegExample60s.PNG)


# Training

To train the model there are 4 ways to go about it

## Unbalanced
The first one is to load as much negative segments as possible and only as many positive as there are. This creates an unbalanced dataset. Make sure that consts.WINDOW_SIZE is high, otherwise, there will be too many negative segments to load into memory.

Here is the breakdown of a unbalanced dataset:

![](unbalancedTrainBreakDown.PNG)

Run analyses will be later on.


## 50-50 training

Second method is the one with the least amount of data. This method wroks by getting all positive segments and then get N negative ones. The problem here is obviously that there is not a lot of data

Here is data breakdown of a 50-50 run:

![](50-50DataBreakdown.PNG)

Accuracy with this method is higher, however, due to the low amount of datapoints, it could use more data.

## 50-50 advanced

To combat the low amount of data with the 50-50 training, there is the advanced method. 

Here is diagram showing what is being done:

![](advancedExtractSchema.PNG)

This will result in more segments according to the seizure duration allowing to get a lot more positive segments and by extension, more negative segments.


Here is the breakdown of an advanced dataset:

![](50-50AdvancedBreakdown.PNG)

## Extracted features

Instead of feeding raw data, to the model preprocessed statistics could be used. This takes forever to load and the objectif of this project is more about what settings affect in what way


## Warning
The way the data is gathered depends heavely on the consts file. Changing some values there will drastically change the dataset and will also change the accuracy of the model in the end. Always check what settings have been used to evaluate if the accuracy is realistic.

## mylib
mylib is a small python file that regroups some function, to avoid code repetition. 

### processDF
The most important function there is the processDF function. This function takes a array of tuple that the patient class returns and returns a scaled x and y of the data.

ProcessDF also handels Nans. It applies backfill forwardfill and fill 0 in sequence.

Here is an example:

![](BerforeFillNa.PNG) 


Becomes:

![](AfterFillNa.PNG)

### Save run
This function saves a run into a.csv that is passed through params. This function takes all constants from that run and saves it into a new row. The most important metric is accuracy or Acc for short.

## The saved metrics:

 * Date
 * The date and time of the run
 * Description
 * The type of run (Unbalanced, 50-50, 50-50 advanced)
 * Train_Data_length, Val_Data_Length and Test_Data_Length
 * The amount of data points for each set
 * Loss of that run
 * Fp => False positives while predicting the test set
 * Fn => False negatives while predicting the test set
 * Acc => Accuracy while predicting the test set
 * EPOCHS => the amount of epochs run
 * BATCH_SIZE => Batch_size for the fit function
 * After that, it is settings form the consts setting

Here is what it looks like:

![](RunExample.PNG)

# Accuracy
The accuracy is how likely the model is able to predict a class provided that that class is as likely as the other. In other words, if the model has to predict 100 seizures and it gets 60 right, it has an accuracy of 0.6.

These 100 seizures to predict are called the test set and it is possible to choose which patients are the test subjects. The patients that are used for the test set are never used to train the model to avoid overfitting.


## The test set

Well here comes the big problem. Each patient will have its own little specifications and way to signal a seizure. So during testing has shown that some patient just tank the accuracy when they are put into the test set. The reason for this may be that patient is different. Another reason would be that the labels are not of good quality. Either way, patient "MSEL_01110-ICU" is going to be used as this patient has been labeled in the ICU so his seizures are likely well labeled and "MSEL_01575" as he has a lot of seizures. This puts our test set at 182 datapoints (91 positive 91 negative).

Most of the time in machine learning, The test set is a % of the entire set like 33% but since the entire set can change a lot depending on the const settings, this method is not advisable here because doing that way would mean that the test patient has seizures in the train set. The one in the test set will not be used for training, but since the model does have other similar datapoints, it will be able to learn more personalized seizures and therefore be more accurate. On the other hand, a new patients accuracy would be totally unknown.


# Runs
Now that we can train models, we can run the parser with different const settings to try to find the best options.
Each time the best constant has been found, the following runs will feature that constant. The overall accuracy should therefore increase.

All runs are in the runs folder with the [name].csv inside the wiki. There is a lot more details inside there if there are metrics that need further analysing.

# Unbalanced training

The following runs will be using the unbalanced training method

## Channels

Each run will feature only 1 channel at a time. The accuracy is then ploted into a bargraph and shown bellow.

![](UnbalancedChannel.PNG)

As we can see Accelerometers do not help in predicting a seizure. This is normal for 2 reason. The first, most seizures are not convulsionory. The second reason is because if the patient does have a seizure with convulsions, it would be during the seizure not before.

HR is the most important when it comes to unbalanced training. So this indicates a change in HR before a seizure.

## Channels combined

Now instead of using only one channel, the runs will have combined channels loaded. Accelerometer is left out as it is not relevant in predicting seizures.

![](UnbalancedCombined.PNG)

Combining TEMP + HR gives the best result by far crosing the 80% accuracy. Even more intersting, the amount of false positves is at 0.

# Balanced training

Same as with unbalanced training, but using the standard 50-50 training method.

## Channels

![](BalancedChannel.PNG)

In this case, temp is more important compared to the unbalanced training. The reason for this diffrerence is unknown.

## Channels combined

![](BalancedCombined.PNG)

# 50-50 advanced

Because the 50-50 advanced has the most datapoints and is infact a balanced dataset, anaylsing finding the best model will be made with this method.

## Channels

![](ChannelAccuracy.PNG)

As we can see Accelerometers do not help in predicting a seizure.
More interestingly, BVP does not seem to help much either and TEMP is by far the best channel.

This indicates that a change in body temprature is possible before a seizure.

The next runs will combine channels one after the other.

![](ChannelAccuracyCombination.PNG)

Here it looks like that the combination BVP + HR + TEMP is the best. It looks like EDA + HR is as good but I ran these 2 a few times more and EDA + HR is definitely less consistent.
From now on, all the following runs will be using BVP + HR + TEMP

## Positve extract interval

This value sets the jump interval at which the parser extracts positive segments during a seizure. The lower this value, the more data there and the more similar the data will be as the segments will be closer to each other. So there is a sweetspot to find. Also, a lower jump does mean longer loading times for the parser.

![](PostiveExtractInterval.PNG)

It looks like too low is definitely worse but after that, it mostly just affects loading time. From now on 20s looks good.


## Prediction length

When it comes to prediction length (the amount of time we take to predict a seizure), I first thought the more the better. That does not seem to be the case as with testing, too much data does not equal better. What is important is that the data is meaningful. Also, a longer Prediction length would equal to longer loading time and too long might overflow the RAM of the machine0.

Here is how prediction length affects the accuracy of the model:

![](PredictionLength.PNG)

Interestingly, 25 seconds is not that good and 30 seconds is decent. I really can't explain that.
Because of loading time, I will use 10s.


## Window size
As explained before, window size is an arbitrary value representing the jump between negative segments. Logically, window size should just be > prediction length since it's just important that the jump is longer than the segment so that we don't take 2 times the same data. It can also not be too big. Otherwise, the jumps will be too big and there won't be enough available negative segments to extract.

So to test window size, I will set prediction length at 10, and window size at 10

Here are the results:

![](WindowSize.PNG)

I would say that the deviation is within margin of error.
Also, we are getting our first modes with an accuracy above 0.9 which is great.


# Best run

The model that performed the best has been run on the 25.01.2022 with an accuracy of 0.923 twice in a row,

On a test set that has 182 entries. Out of the 182 entries there have been 14 miss prediction. Out of these 14, 1 was a false positive and 13 false negative.

In the real world, if we were to try and predict the seizure of a patient, we would for example run a prediction every minute. If the prediction equals to a seizure, the patient would be notified. Now there are 1440 minutes in 24 hours. With an accuracy of 0.923, that would give us 110 missprediciton. Now, most patient do not make a seizure every second minute. It's more like once or twice a day. So the accuracy calculated like I do is not really applicable to a real world patient using the empatica to predict seizures.

## Retesting the best settings

To make sure that this wasn't a fluke, I ran the model a few more times with the same settings:

![](BestModel.PNG)

Here the average accuracy is 0.87 so 0.923 is definitely an outlier

## How to find out the real accuracy

If the model would need to predict a seizure every minute, the best way to calculate the real world accuracy would be to take the test patients, set the window size to 1 minute and extract as many segments as possible while looking at the labels to set the target. This would take a long time as the amount of data points would be gigantic.
The real world accuracy would be lower.

# Future Research directions

## Automatically finding the best settings

Running the model like I did (manually setting each const) takes a lot of time and therefor makes it almost impossible to find the best settings. It should be possible to develop a program that does that automatically.

## Feature extraction

Feature extraction like mean median variance and others also take a lot of time. If it is possible to automatically set the const files constants, a feature extraction is possible as it would allow to just let the model run for days on end. With feature extraction, I do think that a higher accuracy is achievable.

## Implement the model into an app

For now, the model only learns through recorded data. The next step would be to have an app (mobile or desktop) that takes live data from the emphatic and does prediction in real time.

## Automatic labeling

Using the accelerometer, it may be possible to label seizures with convulsions automatically.

## Use the other wearable devices

Using the byte flies or other wearable devices in tandem with the emphatic may increase the accuracy. Maybe not, since they probably measure similar things.

## Train the model on a bigger dataset

Towards the end of this project, it has been found out that the downloader provided by [seer-py](https://github.com/seermedical/seer-py) does only download data of 10 patients. One of which did not use the empatica. The library does not download all the data because the script /Example/msg_data_downloader.py does not have all study id's. These id's can be found in the url while looking at a detail of a study


# Conclusion

Predicting seizures using the empatica E4 and deeplearning with keras, is significantly more accurate than a random predictor. If deeplearning is feasable for predicting real world seizure is still to be determined by future research. The problem lies in the amount of seizures to predict in any given day. Too many false positives will stop the patient from paying attention, and too many false negative will not help the patient with preventing accidents as a result of seizures.


Since the testing has been made on a balanced dataset, the accuracy needs to be treated as such. A real world accuracy would be lower.
