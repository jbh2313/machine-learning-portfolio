#!/usr/bin/env python3

import numpy as np
import re   
import math

# A generalized open function that takes an input file, regex pattern, 
# and a capture group order for arguments. Uses a generator and returns
# the match from the regex.
def parse(infile, patob, captureOrder):

    with open(infile, 'r') as f:
        line = f.readline()
        while line:
            result = patob.match(line)
            try:
                yield [result.group(i) for i in captureOrder]
            except:
                pass

            line = f.readline()

# The energy function. Takes matrices for the atom coordinates, charges,
# and atoms of a respective ligand and protein, as well as the params file.
# Returns the energy for each rotation.
def energyFunc(lCoord, lCharge, lAtoms, pCoord, pCharge, pAtoms, params):

    tempV = 0

    for x in range(len(lAtoms)):
        for y in range(len(pAtoms)):

            # Euclidean distance
            distance = np.linalg.norm(lCoord[x] - pCoord[y])

            # Distance-dependent dialectric constant
            if distance >= 1.32:
                disDial = 6.02944 + 72.37056 / \
                (1 + 213.5782 * \
                math.exp(-0.018733345 * 72.37056 * distance))
            else:
                disDial = 8

            VE = (138.935485 * ((lCharge[x] * pCharge[y]) / 
                 (disDial * distance)))

            # Searches for the atom combination in the 'params' dictionary. 
            # Tries the opposite combination if it fails.
            try:
                C = params[lAtoms[x]+pAtoms[y]]
            except:
                C = params[pAtoms[y]+lAtoms[x]]

            VLJ = (C[1] / (distance / 10) ** 12) - \
                  (C[0] / (distance / 10) ** 6)

            tempV += (VE + VLJ)

    return tempV

def main():

    regex = '^ATOM.+?([A-Z]+\d?).+?(-?\d+(?=\.)\.\d*)[\s]+?' \
            '(-?\d+(?=\.)\.\d*)[\s]+?(-?\d+(?=\.)\.\d*)[\s]+?(-?\d(?:\.?).*)$'
    regex2 = '^([^\s]+)[\s]+([^\s]+)[\s]+([^\s]+)[\s]+([^\s]+)$'
    regex3 = '^ATOM.+?(-?\d+(?=\.)\.\d*)[\s]+?(-?\d+(?=\.)\.\d*)'\
             '[\s]+?(-?\d+(?=\.)\.\d*).*$'
    patob = re.compile(regex)
    patob2 = re.compile(regex2)
    patob3 = re.compile(regex3)
    protCoord = [[], [], []]
    ligCoord = [[], [], []]
    protCharge = []
    ligCharge = []
    protAtoms = []
    ligAtoms = []
    trueCoord =[[], [], []]
    params = {}
    beta = 0
    V = 9.99e12
    Ry = np.array([[math.cos(beta), 0, math.sin(beta)], \
                  [0, 1, 0], [math.sin(-beta), 0, math.cos(beta)]])

    # Opens the '.params' file and stores the results in a dictionary with
    # concatenated atoms as keys and a list of the C6 and C12 values as
    # values.
    for line in parse('../data/ffG43b1nb.params', patob2, \
                     [i for i in range(1, 5, 1)]):
       params[line[0] + line[1]] = \
             [float(line[2]), float(line[3])]

    # Opens the ligand starting and actual files and the protein file and
    # appends the necessary info to their respective lists.
    for line in parse('../data/ligand_starting.pdbm', patob, (2, 3, 4, 5, 1)):
        for i in range(3):
            ligCoord[i].append(line[i])
        ligCharge.append(float(line[3]))
        ligAtoms.append(line[4])
    ligCoord = np.array(ligCoord, dtype='float64').transpose()

    for line in parse('../data/protein.pdbm', patob, (2, 3, 4, 5, 1)):
        for i in range(3):
            protCoord[i].append(line[i])
        protCharge.append(float(line[3]))
        protAtoms.append(line[4])
    protCoord = np.array(protCoord, dtype='float64').transpose()   

    for line in parse('../data/ligand_actual.pdb', patob3, (1, 2, 3)):
        for i in range(3):
            trueCoord[i].append(line[i])
    trueCoord = np.array(trueCoord, dtype = 'float64').transpose()

    initRMSD = math.sqrt(1 / 3) * np.linalg.norm(trueCoord - ligCoord[:12])

    print('Writing to \'output.txt\'')

    with open('../output.txt', 'w') as outfile:

        # Rotates the ligand atom and updates the 'Ry' rotation matrix on
        # each iteration. Saves the most favorable energy, ligand coordinates,
        # and beta angle and writes them (along with the initial and final 
        # RMSD) to an output file named 'output.txt'.
        for w in range(0, 100, 1):
            cos = math.cos(beta)
            sin = math.sin(beta)
            nsin = math.sin(-1*beta)

            if abs(cos) < 1.0e-14:
                cos = 0
            if abs(sin) < 1.0e-14:
                sin = 0
            if abs(nsin) < 1.0e-14:
                nsin = 0

            Ry[0, 0] = cos
            Ry[0, 2] = sin
            Ry[2, 0] = nsin
            Ry[2, 2] = cos
            ligCoord = np.dot(ligCoord, Ry)

            tempV = energyFunc(ligCoord, ligCharge, ligAtoms, protCoord, 
                              protCharge, protAtoms, params)

            if tempV < V:
                V = tempV
                bestCoord = ligCoord
                bestAng = math.degrees(beta)
                bestRy = Ry

            outfile.write('Beta Angle: %.2f degrees\tDocking Energy: %f\n' \
                          % (math.degrees(beta), tempV))

            beta += (2 * math.pi) / 100


        finalRMSD = math.sqrt(1 / 3) * \
                    np.linalg.norm(trueCoord - bestCoord[:12])

        outfile.write('\n\nBest Docking Energy: %f\nBest Angle: %.2f degrees' \
                      '\n\nBest Coordinates: \n%s\n\nRotation Matrix: \n%s\n' \
                      '\nInitial RMSD: %f \tMost Favorable RMSD: %f\n' 
                      % (V, bestAng, bestCoord, bestRy, initRMSD, finalRMSD))

if __name__ == '__main__':
    main()
