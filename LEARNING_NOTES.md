# Learning Notes

Use this log to record what you built and learned during each session.

## Day 1 — Project setup

### What I intended to build
- Establish the repository structure and local Python setup.

### What I implemented
- Starter module folders, project documentation, dependency list, and a placeholder Streamlit app.

### What I learned
OpenCV usage
- the purpose of using OpenCV for pre-processing of the image, converting it to grayscale(remove colour) to reduce the data size by 2/3 so that the AI model can process the image faster. Anyways, colour wont help to identify what the object is also
- 

Notes for OBJECT DETECTION, what it returns: a label, confidence score and bounding box
Label: like a class, what the object is
Confidence Score: how sure the model is about its prediction, expressed as a number between 0.0 to 1.0, so if 0.85 is 85% confident
Bounding Box: the exact coordinates showing where the object is located in the image, is that rectangular box drawn tightly around the detected object. In openCV python, it is defined as the x-min, y-min,x-max,y-max

IoU aka Intersection of Union: a score from 0.0 to 1.0 that measures how accurately the model's predicted box overlaps with the real boxes (drawn by human), if it is a 1.0 means 100% perfect match, usually >= 0.5 is considered correct


Precision and Recall
Precision is how often the detector is right when it predicts an object, recall measures how many of the actual objects in the image is successfully found


### Problems encountered and how I resolved them
-

### What I can explain without assistance
-

### What I still do not understand
-

### Next session
- Load an image with OpenCV and inspect its dimensions and colour channels.
