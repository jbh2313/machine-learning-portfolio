#!/usr/bin/env python3

from pathlib import Path
import gzip
from Bio import SeqIO
from sklearn import preprocessing as pp
import time

def main():

    # EG.name.txt has the names of the E columns in the 57epigenomes files
    time0 = time.time()
    p = Path(__file__).resolve().parents[1]
    #filePath = p / 'data' / 'datasets' / '57epigenomes.median_expr.txt'
    #filePath = p / 'data' / 'datasets' / '57epigenomes.RPKM.pc.gz'
    filePath = p / 'data' / 'datasets'
    promoters = []
    seqArr = []
    ensIds = []
    labelEncode = pp.LabelEncoder()
    oneHot = pp.OneHotEncoder(sparse=False)
    with gzip.open((filePath / 'hg38_promoters.fa.gz'), 'rt') as fa:
        for record in SeqIO.parse(fa, 'fasta'):
            #print(len(record.seq))
            #promoters.append(record.seq)
            ensIds.append(record.name)
            labeledSeq = labelEncode.fit_transform(record.seq[0:100])
            oneHotSeq = oneHot.fit_transform(labeledSeq.reshape(labeledSeq.shape[0], 1))
            seqArr.append(oneHotSeq)
    time1 = time.time()
    print(seqArr[0:3])
    print('Time: ', time1-time0)
    #print(promoters[0])
    #labeledSeq = labelEncode.fit_transform(promoters[0])
    #labeledSeq = labeledSeq.reshape(len(labeledSeq), 1)
    #oneHotSeq = oneHot.fit_transform(labeledSeq)

    #with gzip.open(filePath, 'r') as f:
    #    line = f.readline()
    #    while line:
        #    print(line)
    #        pass
    #        line = f.readline()


if __name__ == '__main__':
    main()
