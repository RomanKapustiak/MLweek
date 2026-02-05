1. Fingerprint (fingerprint.py)
This method creates a unique "fingerprint" of an audio file. 
Various types of features are extracted: chroma shows which notes are playing, MFCC describes the timbre of the sound, spectral features reflect energy distribution across frequencies, tonal relations capture harmonic structure, and rhythmic parameters describe tempo and dynamics. All these numbers are combined into a single vector of 113 elements and normalized to unit length. To compare two files, the dot product of their vectors is computed, giving cosine similarity from 0 to 1.

2. Spectral (spectral.py)
This method works with mel spectrograms, which show how the sound spectrum changes over time. Audio is transformed into a matrix where rows are frequency bands and columns are time frames. For comparison, DTW is used to find optimal alignment between two spectrograms. The algorithm builds a matrix of accumulated distances and finds the path with minimum total cost. The result is converted to similarity using the formula 1/(1+distance).


3. Chroma (chroma.py)
The baseline method focuses on musical harmony. Audio is converted to chroma — 12 values for each time frame, one for each note of the octave (C, C#, D and so on to B). Beat synchronization is applied, which averages chroma across musical beats, making the result tempo-independent. Then OTI (Optimal Transposition Index) is computed via cross-correlation of global profiles. OTI shows how many semitones one chroma needs to be shifted to best match the other. This allows comparing songs in different keys. The final score is the average of DTW similarity and cosine similarity of global profiles.


4. CENS (cens.py)
Works similarly to Chroma but uses chroma CENS instead of chroma CQT. CENS stands for Chroma Energy Normalized Statistics. This version of chroma is additionally energy-normalized and smoothed, making it more robust to noise and recording variations. The weights for computing the final score also differ: 60% from DTW and 40% from cosine similarity . Higher DTW weight means greater emphasis on the temporal structure of the melody.


5. CLAP (clap.py)
Neural network method using a pre-trained CLAP model from LAION. CLAP was trained on millions of audio-text pairs and "understands" music semantically. Audio is first resampled to 48kHz, then split into 15-second chunks. Each chunk passes through a transformer architecture and produces a 512-dimensional vector. Vectors from all chunks are averaged and normalized. Comparison uses cosine similarity. CLAP is automatically invariant to key, tempo, and even instrument changes because it learned to understand musical content at a high level.


6. N-gram (ngram.py)
This method works with MIDI files, not audio. From MIDI, a sequence of notes is extracted and converted to intervals - pitch differences between consecutive notes in semitones. For example, the sequence C4-E4-G4 gives intervals +4, +3. Intervals are grouped into n-grams of various lengths from 3 to 14 notes. For each file, a set of all n-grams is created. Comparison uses Jaccard similarity (intersection divided by union) or Overlap coefficient (intersection divided by smaller size). Using intervals instead of absolute notes makes the method completely invariant to transposition.

7. LSTM (lstm.py)
Neural network method for MIDI. Each note is represented by a triplet of numbers: pitch (height from 0 to 127), duration, and velocity (loudness). The sequence of notes is fed into a bidirectional LSTM with 256 hidden units. The result passes through a fully connected layer and produces a 128-dimensional embedding. The network was trained using Triplet Loss: original and its cover should be close in embedding space, while different songs should be far apart. Comparison uses cosine similarity.


The following dataset was used for training the LSTM:
https://github.com/xuan301/BMMDet_MPDSet


The following repository was used for MIDI extraction: 
https://github.com/Omodaka9375/MIDIfren


<img width="968" height="298" alt="image" src="https://github.com/user-attachments/assets/2d02ceba-8f0c-4f77-bde4-83440f96d7b0" />
