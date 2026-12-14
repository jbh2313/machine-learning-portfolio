#!/usr/bin/env python3

import numpy as np
import argparse

def backsub(A, b):

    # Uses a nested for loop to index the array in reverse order
    solutions = np.zeros(len(b))
    for i in range(A.shape[0] -1, -1, -1):
        for j in range (A.shape[1] - 1, -1, -1):

            # If the first backsubstitution has been made, finds the other 
            # variables to use in the algorithm
            if i == j and j != (A.shape[1] - 1):
                variables = (A[i, j:])

                # Follows the backsubstitution algorithm as shown in the notes
                # and creates a solutions matrix
                for x in range(len(variables) -1, -1, -1):
                    if x == 0:
                        b[i] = b[i] * (1 / variables[x])
                        solutions[j+x] = b[i]
                    else:
                        b[i] = b[i] - (variables[x] * solutions[j+x])

            # Makes the first backsubstitution
            elif i == j and j == (A.shape[1] - 1):
                solutions[-1] = (b[i] / A[i, j])

    return (A, b, solutions)

def solve(A, b, pivotScale):

    # Uses a nested for loop to index the array
    for i in range (A.shape[0]):
        for j in range(A.shape[1]):

            # If i = j and it's not the end of the matrix, finds the values
            # below A[i, j] and uses them to scale the other rows and add them
            # to the current one.
            if i == j and j != (A.shape[1] - 1) and A[i, j] != 0:

                # Partial pivoting and row scaling are used if the command 
                # line argument '-p' is called
                if pivotScale:
                    for x in range(len(A[i+1:, j])):

                        # Partial pivoting
                        if abs(A[i+x+1, j]) > abs(A[i, j]):
                            A[[i+x+1, i]] = A[[i, i+x+1]]
                            b[[i+x+1, i]] = b[[i, i+x+1]]

                    # Row scaling
                    b[i] =  b[i] * (1 / max(A[i].min(), A[i].max(), key=abs))
                    A[i] = A[i] * (1 / max(A[i].min(), A[i].max(), key=abs))

                scaleBy = (-A[i+1:, j] / A[i, j])

                for x in range(len(scaleBy)):
                    A[i+1+x] = A[i+1+x] + A[i] * scaleBy[x]
                    b[i+1+x] = b[i+1+x] + b[i] * scaleBy[x]

            # If i = j and A[i, j] = 0, finds the next non-zero value below
            # A[i, j] and switches the two rows
            elif i == j and j != (A.shape[1] -1) and A[i, j] == 0:
                for x in range(len(A[i+1:, j])):
                    if A[i+x+1, j] != 0:
                        A[[i+x+1, i]] = A[[i, i+x+1]]
                        b[[i+x+1, i]] = b[[i, i+x+1]]
                        break
                    

            # If it's the end of the matrix, decides whether there are one,
            # infinite, or no solutions and calls 'backsub' if one is found
            elif i ==j and j == (A.shape[1] - 1):
                if b[i] != 0 and A[i, j] == 0:
                    solutions = 'No solution'
                elif b[i] == 0 and A[i, j] == 0:
                    solutions = 'Infinitely many solutions'
                else:
                    A, b, solutions = backsub(A,b)

                return A, b, solutions

               
    
def main():

    pivotScale = False

    # Parses command line options
    parser = argparse.ArgumentParser()
    parser.add_argument('--lefthand', '-l')
    parser.add_argument('--righthand', '-r')
    parser.add_argument('--pivotScale', '-p', action = 'store_true')
    args = parser.parse_args()
    A = []
    b = []
    if args.pivotScale:
        pivotScale = True

    # Opens and reads file for lefthand matrix
    with open(args.lefthand, 'r') as lefthand:
        left = lefthand.readline()
        while left:
            A.append(left.strip('\n').split(' '))
            left = lefthand.readline()
        A = np.array(A, dtype='float64')

    # Opens and reads file for righthand matrix
    with open(args.righthand, 'r') as righthand:
        right = righthand.readline()
        while right:
            b.append(right.strip('\n').split(' '))
            right = righthand.readline()
        b = np.array(b, dtype='float64')


    # Calls the 'solve' function and prints the solution(s)
    A, b, solutions = solve(A,b, pivotScale)
    print('Solution: ', solutions)

if __name__ == '__main__':
    main()
