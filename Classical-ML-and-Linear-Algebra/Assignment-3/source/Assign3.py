#!/usr/bin/env python3

import numpy as np
import itertools
from pathlib import Path

class Model:

    # The Model class takes one hyperparameter which corresponds to the 
    # desired number of eigenfaces used in classification
    def __init__(self, hyperParam):

        self.hyperParam = hyperParam

    # Parses .pgm files and extracts the header while converting the .pgm
    # to a vector of size (h*w) * 1. Each image is appended to 'imgArr' with
    # the total number of columns equal to the number of images
    def imgParse(self, infile):

        imgArr = []
        imgNames = []
        header = ''
        headCount = 0

        for img in infile.iterdir():
            with open(img, 'r') as f:

                # All images are assumed to be the same size
                if headCount == 0:
                    for x in range(3):
                        header += f.readline()
                    headCount += 1

                else:
                    for x in range(3):
                        f.readline()

                pixels = []
                line = f.readline()
                
                while line:
                    pixels.append(line[:-1].split(' '))
                    line = f.readline()

                # Ignores the files created by the program
                if img.name == 'avgFace.pgm' or img.name == 'eigFaces.csv':
                    pass

                else:
                    imgArr.append(list(itertools.chain.from_iterable(pixels)))
                    imgNames.append(img.name)

        imgArr = np.array(imgArr, dtype='float64').transpose()
        return header, imgArr, imgNames

    # Generates .pgm files and takes the header, image, filepath and name
    # as arguments
    def pgmGen(self, header, pixelArr, filePath='.', fileName='genericFile'):

        filePath = filePath / fileName

        # Takes the header and parses it into an int-valued dimension list
        dimensions = list(map(int,header.split('\n')[1].split(' ')))
        height = dimensions[0]
        width = dimensions[1]
        pixelArr = list(map(str, itertools.chain.from_iterable(pixelArr)))

        with filePath.open('w') as f:
            f.write(header)

            # Divides the array into even rows according to the image width,
            # then writes the maximum number of lines given that max line 
            # length must be 68 and 68/4 = 17 
            # (assuming all 3-digit #'s in a row)
            for i in range(width):
                for j in range(len(pixelArr[(i*height):((i+1)*height)]) // \
                        17):

                        # Converts each slice of the pixel array to a string
                        f.write((' ').join( \
                        pixelArr[(j*17 + height*i):(((j+1)*17) + height*i)])\
                        +'\n')

                # The remaining pixels are converted to a string
                f.write((' ').join(pixelArr[
                ((height - height%17) + i*height):(height + i*height)])+'\n')
        
    # Given a training directory, uses the images within to train the
    # facial recognition algorithm
    def train(self, filePath):

        header, trainArr, trainNames = self.imgParse(filePath)

        # Calculates the average face phi and subtracts it from the array of
        # training images
        phi = np.divide(np.sum(trainArr, axis=1), np.size(trainArr, 1))
        phi = phi.reshape(phi.shape[0], 1)
        A = np.subtract(trainArr, phi)

        # Takes the eigendecomposition of AT@A (eigenvalues w and 
        # eigenvectors v) and creates the orthonormal face space E
        w,v = np.linalg.eig(((A.transpose()) @ A))
        E = A @ v
        E = np.divide(E, np.linalg.norm(E))

        # Sorts w and returns an index of the sorted array, which is then
        # reversed. Then uses the index to pick the top eigenfaces from E
        wIdx = np.argsort(np.abs(w))[::-1]
        topE = E[:, wIdx[:self.hyperParam]]
        np.savetxt(filePath / 'eigFaces.csv', topE, delimiter = ',')
        Y = (topE.transpose()) @ A

        avgFace = np.rint(phi)
        avgFace = avgFace.reshape(avgFace.shape[0], 1).astype('int')
        self.pgmGen(header, avgFace, filePath=filePath, fileName='avgFace.pgm')

        return phi, topE, Y, trainNames

    # Uses the train directory, as well as the average face, top eigenfaces,
    # training coordinate space, and training file names as arguments. Then 
    # classifies each training image by subject
    def test(self, filePath, phi, topE, Y, trainNames):
        
        predictedNames = []

        # Subtracts the average face from the training images and calculates
        # their coordinates on the face subspace.
        header, testArr, testNames = self.imgParse(filePath)
        A = np.subtract(testArr, phi)
        omega = (topE.transpose()) @ A

        # Goes throgh each image in the difference vector, then calculates
        # the min of the norm of the image compared to each other image
        for i in range(omega.shape[1]):
            diffVec = np.subtract(omega[:,[i]], Y)

            predictedNames.append(\
            trainNames[np.argmin(np.linalg.norm(diffVec, axis=0))])

        return predictedNames, testNames

    # Calculates the accuracy of the classification
    def accuracy(self, predictedNames, trainNames, testNames):

        predictedSubj = list(map((lambda x: x.split('_')[0]), \
                        predictedNames))

        testSubj = list(map((lambda x: x.split('_')[0]), testNames))

        correct = list(filter(
                  None, (i == j for i,j in zip(predictedSubj, testSubj))))

        accuracy = len(correct) / len(predictedSubj)
        
        return accuracy

def main():

    p = Path(__file__).resolve().parents[1]
    trainFile = p / 'data' / 'attDataset' / 'train'
    testFile = p / 'data' / 'attDataset' / 'test'
    
    alg = Model(20)

    avgFace, eigenFaces, Y, trainNames = alg.train(trainFile)
    predicted, testNames = alg.test(testFile, avgFace, eigenFaces, Y, trainNames)
    accuracy = alg.accuracy(predicted, trainNames, testNames)
    print('Predicted images:\n', predicted)
    print('\nPrediction accuracy: %.2f%%' % (accuracy * 100))

if __name__ == '__main__':
    main()
