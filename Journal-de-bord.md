## 21.09.2021 recherche
Wrist band

According to my research there are 2 types of wristbands allowing to detect seizures. There is one called the Embrace wristband which uses an embedded machine learning-based generalized tonic-clonic seizures. This one is not usable for us as we want to use a centralized deep learning algorithm (as far as I understand).
The second wristband is called the E4 wristband. This one comes with a desktop app that uploads the sensor data to a cloud. So, I guess that there should be databases we can access for this specific brand of wristbands.

https://www.empatica.com/research/e4/
https://onlinelibrary.wiley.com/doi/full/10.1111/epi.16967
https://www.mdpi.com/1424-8220/17/10/2338 this publication looks really promising to get a dataset to train our DL on but I can’t seem to find the set publicly
https://infoscience.epfl.ch/record/284973?ln=en Looks lit too. Might be able to get my dad to get that juicy data
https://www.epfl.ch/labs/esl/research/system-level-design/detection-of-epileptic-seizure/

## 28.09.2021 More research
Today I want to start of by making a bit of planification. Since I don't really know what the end product will be, I will ask.

For the dataset, my teacher was able to find a really promissing set. They have data for the empatica E4 with 9 patients with a bout 5-9 days worth. It's not a fuck ton but exactly what we need to start testing.
To get access we need to find a secret phrase that shows we watched a video.

The phrase is *Be excellent to eachother*. Next step is to send them an email telling them we've found it. After that, we should get access as they seem really chill about the process.

Intersting things from the video:
They have a python script that downloads the data in json form. The library to do so is called seer-py (pip install apparently) https://github.com/seermedical/seer-py/blob/master/Examples/msg_data_downloader.py

I still need to get access to it to test it but it deffinietly looks promising.
Also, I think they allow to send them the algorithm to evalutate the effectifness and there is a leaderboard and prizes. I do think tho, that this is only for the EEG dataset idk.

## 05.10.2021 the data is here

The research center in melbourne gave us access to their database. To download the data, I needed to run a python script that is going to go through each patient and download all sensor values and put it onto a local folder. Turns out, it takes a REALLY long time and I can't run it on my labtop as just closing my screen would abort the download and I'd have to restart (at least I think so). Anyway, my pc at home is on 24/7 so I just run the script on that one so it can take the time it wants.

In the mean time, I now know how the data is structured. The sensor data is in a .edf file format and each patient has a .csv file that labels where seizure happened (start/stop time the affected brain zone etc.)

So for today I need to write my cdc and maybe learn how to read .edf files and plot the signal with the seizure times labled on it. I don't think I will be able to do all that today but we'll see.

These people made an model with ml and won the contest made by epilepsyecosystem.com so I inspire my project from them. As far as I understand, they used the eeg not the wearable dataset.

[NotSoRandomAnymore winner](https://github.com/epilepsyecosystem/1stplace_notsorandomanymore)

I wrote the cdc now so I will push it to the wiki and tell my teacher that she can give me feedback on it.

# 19.10.2021
I started off by explaining how I am planning to parse the data. We then talked about working more togethere with mr schmid so I will need to make sure we have the same way of dividing the data. that should not be that big of a problem.

Today I want to continue to write my parser so before I even start looking at making a model.
Also, a little change of direction, tensoflow is to complicated with a kearas framework so I will work with kearas instead. But that will only come in a few weeks.

For the dataparser, I realized that I need to be able to parse a sample on the fly and return that one. So I want to keep all files in a dict like
0 => ["./Data/fileAcc y 0","./Data/fileAcc x 0"]
1 => ["./Data/fileAcc y 0","./Data/fileAcc x 0"]

where the key is that paquet id. So if I neeed data from the package 10 I can just call dict[10] and have the path to all files.

The dict parser is ready, now I need to find a way to load all package of one id. Something like loadID(10) which will retrun a pamdas dataframe like
| Acc x | Acc y | Acc z|
|------|------|------|
| 0.56553 | 0.546 | 0.998|
| 0.13 | 0.16 | 0.28|

right now I have a readparquet function which just reach one package of one channel and I want a fucntion that reads all channels of one package

# 26.10.2021
So the way I inteded to arrange the parser does not work. Some of the channels of the empatica (eda temp and others) have a lot of holes. This makes it so that some parquest files are shorter in time than others. So I will need to restart...

Now, how do I find out what file has the data I am interested in? For example from second 10 to second 40? well it's inside the metadata of each channel.

So I will write a class that loads that metadata and I will go from there

So I can read the csv into a df and I also add 2 columns namely segments.stopTime and file. stopTime is the stopTime of that currnet parquest file and file is the file location on the disk
Next step is to write a function that can read dynamicaly.
Thinking about it, this is like using the harddrive as RAM. I don't really have a choice though since the dataset is huge.

I have written a function that takes a starttime and stoptime and finds out in which file to look for that data

The function now appends together all the files and cuts out the right segment.

I think I did it!!!

I will have look with some plots...
![[C]()](EDASegmentExample.PNG)

I mean looks like a graph to me ¯\\_(ツ)_/¯


# 02.11.2021
Last week, during a break I worked on intagrating multple channels into 1 class. That way we could parse all the channels of one patient during one segment of time.
With all channels on we get:
![[C]()](firstAllChannelCap.PNG)

Now that we can do that, I need to figure out how the timestamps work. They aren't unix...

Looks like they are unix but in ms. So a TimeStamp * 1000 would work in our dataframe.

I will write some function to move from one the the other

Done now I need to load the labels and then be able to extract segments out of the data.

Looks like it is working:
![[C]()](positiveEDA30Seconds.PNG)

These are all EDA segements that end right at the start of a label.
So with all the other channels, the AI would need to predict: Yes patient will have a seizure

Next step is to find a way to extract negative segments. I need to be more carefull here since I can't just randomly pick data. I need to make sure that:
 * There is no hole in the segment (easy)
 * Can't intersect with a positive label (hard)
 * Don't take segements right at the start of a dataset (easy)

Maybe I need a way to flag segments so I don't make the mistake of loading the same data twice?

After meditating, I am pretty sure I could write an algorithm that generates an array of timstamps. I would need to cut up the data into little chunks (I wouldn't cut it just, you know, have timestamps spaced out) and then check them all if they intersect with a positive label. Also, positve labels would not only intersect before, also after the label.

So if a negative timestamp intersects with -30s or +30s of a positive, I would pop that timestamp and jump to the next one

## or

If a timestamp does have missing values

P.S.
I pull these numbers out of thin air. I will add consts so we can customize later down the road


I have notied some inconcistencies in my code. Notably, I have labels loaded inside the channel class which makes absoltely no sense since it is the same for all channels, I will move it to the patient class which also means I need to move getpositvesegments.


I just discovered that that some labels of patient 172 are outside of the stopTime of the last parquet which makes absolutely no sense and I don't really know what to do about it. What else is wrong in there? I first thought that the data was just not continuous during that segment but I was wrong.

So for next week I will need to start writting the algo that generates the timestamps

# 9.11.21
Today I want to learn how to do actual machine learning. I have once made a model that predicts bitcoin prices so I will inspire my code on this.
To start, I will follow a tutorial on google.

The tutorial was about keras and just how to compile / build a model. I will try to apply this onto my project.

To be able to apply it to my project I need to implement the function that generates negative labels based on some constants.

The code is ready, for the most part, it is the same than the positive labels with some extra tests.

Next step is to write a function in mylib that transforms these dataframes into x and y that is scaled

The preprocessing lib is done, I will apply a model on that data and see what it looks like
We get about 0.72 accuracy. The model I wrote here is using tensorflow, and there are a lot of warning/errors.

# 16.11.21
Today I want to rewrite the model with keras instead of tensorflow. To be able to do this, I will stop using pycharm and move to a jupyter-notebook because otherwise I will waste too much time loading data.

I was able to train a model with using only keras. Seems to be pretty good with 0.92 accuracy.
Next step is to train, test, and validate with all the patients. Up until now, I used one patient for everything. This is where a notebook is just better.

Seems to be crashing with more than 1 patient. I don't know why yet. Somethign seems off with some patients.

There was a bug in the getNegativeLabels() that would append an empy df if the data was determined unusable. It's fixed and now I can train on all patients.
I used out of the 8 patient, 6 for train, 1 test 1 validation.

I need to start analysing the result/accuracy.

The model seems to just always predict 0. So no seizure. That was a fear of mine since the dataset is so unbalanced.

# 23.11.21

Today I want to find a way to train and not have the model just always predict 0.
I have found this (https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) which explains how to handel unbalanced dataset

I will follow that tutorial.
I did the entire tutorial and exepct some nice graphs, I don't think that helped much. I need to conact mr carino to see how he would keep going from here.


Option 1 would be to make sure that the dataset is 50/50. I think that would be a shame because that would mean that most of the dataset would not be used. I would need to write a function that gets n negative segments.
Option2 Maybe replace the data with features. Like mean,meadian variance etc and send that through

I will try option 1.

Option 1 looks promissing but since the validation set is so small, I have a hard time understadning if random would not be better

# 30/11/2021

Today my goal is to find a model and make it work as best as I can using the knowledge I have gained so far.

So far, the main problem is that we have 154 usable seizures in total. That is not a lot for a dataset. My idea for now (I guess I want to prove my concept) is to find a way to get more data whilst still keeping the amount of postives vs negatives 50-50. Right now, each label has a duration, so it is possible to extract more datasegments that do not nesecerarly end with a seizure but could already be happening during the segment.

So I need to write a function that extracts this data.

Seems to work. Now I want to write a new notebook that trains on this bigger 50 50 dataset.

I have found out that I was writing a stupid model that has 2 output neurons. This is not the Norm with a binary classification so I will change all my previous models to use the sigmoid neuron as the output.

This is also why most of my models would just always predict 0 I think.


With the corrected output layer, I get 0.6 accurracy on the standard 50 50 training.

# 07/12/2021

Today I want to updated the advanced positive segment parser as right now it does not take a end offset into account. Should be pretty straight forward. With that update we get an accuracy of 0.73 which is acutally pretty good. 

I will now make sure that NANs are not set to 0 and actually make a mean between before and after. That way we can have better data. And after that, I want to try to extract features in a defined window size. For example with a 60 sec long segment, we get a window size of 2 sec and extract mean median variance of each gouping and send that thourgh the model.


Alright to fill NaNs I used backfill, then forwardfill and then fill 0. Means don't seem to be common, at least pandas does not offer such a thing.

Training with this does not seem to increase the accurarcy by any significant amount. It's still around 0.7. I did try to increase the features length from 10s to 30s and that did improve accurarcy to 0.8. Nice.

Next step is to extract features and see if that does it make it better.

I'm having trouble with some settings. In some instances, there seems just randomly be some missing data which raises a ValueError when the scaler is trying to fit.

# 14/12/2021

Today I want to find out why in some instances the scaler raises an error. I did wrote some code last week that would anaylse in what instances these errors happened. It's that some segments do not have the same amount of rows as all the other segments.

So I am pretty sure that this happens if all channels stop at the same time and do not start before stop time. This would make it so that the isContinous function does not detect any annomaly and still load.
Once we try to fit, some segents will not get into the the input of the model.
So my solution is to make a sanity check before we return a built dataframe and print a warning if that check fails and return None.

Next, I want to write a funciton into myLib that saves runs into a csv file. That way we can safe settings and results together and go back if some settings were better than others.

The csv safes the time of the run, the type of run accuracy and all the other metrics and also the constants of that run.

I might add something that safes the model alongside with it. I don't know if that is usefull yet.

Next I want to find the easiest way to extract timeseries features.

I am pretty sure that my parser could be improved. Right now, I open and close files really often. I wonder if it wouldn't be smarter to just load everything of one patient into one big df. If done right, loading times could be lowered I think.

# 18-19/12/2021

Today I want to make runs, clean the code and just see what is possible to do.
Firstly, I want to run all types of models and find which one seems to be the most accurate.
All the runs I make will be in the runs.csv file.

I can see that 0.8 accuracy is easy with the 50-50 advanced. Not only that, I even disable the advanced extract for train and val data.
So pertty nice.

I found a very weired thing that would completly screw the accuracy of the 50-50 advanced.
Here are 2 runs with almost the same settings eccept one:

|date|description|Train_Data_Length|Val_Data_Length|Test_Data_Length|loss|fp|fn|acc|EPOCHS|BATCH_SIZE|PREPREDICTION_LENGTH|OFFSET|POSITVE_INTERSECT_SIZE|WINDOW_SIZE|POSTIVE_EXTRACT_INTERVAL|POSITIVE_EXRTACT_END_OFFSET|CHANNELS|
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
|19.12.2021 13:05|50/50 advanced|1358.0|24.0|84.0|0.462|0.0|12.0|0.857|50.0|64.0|5.0|1000.0|65.0|10.0|10.0|20.0|BVP HR TEMP|
|19.12.2021 13:04|50/50 advanced|1358.0|24.0|84.0|0.894|20.0|24.0|0.476|50.0|64.0|5.0|1000.0|65.0|905.0|10.0|20.0|BVP HR TEMP|


The ONLY diffrence is the window size. Which is the iteration step when extracting negative segments. I cannot explain why that happens. I will make a few runs with diffrent window sizes. It is important however to remember that for the train and val data, we do use the same settings. In other words, train of run with window size = 10 is != to train with window size = 905.
I may need to make sure that these do stay the same between runs to make the accuracy more comparable all though we need to remember that chaging prediction length will change the dataset. All I can do is to make sure that we get the segements allways from the same time for test and val. This is what I will do now.

So I've modified the way I extract test and val data. It will always get the same timestamps now.

After runing it a lot, I've found that it does not look like it influences the accuracy that much.

Now, I ran the model while incrementing window size. For some reason, 10s window size with 5s prediction length is the best combination but, it shouldn't change anything. I sill can't explain it and will talk about it with a teacher.


# 21/12/2021
Today it's all about running, the model and making tests. I want to start making run batches to graph accuracy. I may write some code that would autmatically make runs without chaning the output manually