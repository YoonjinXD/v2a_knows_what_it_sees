# **Finding off-screen sounds in video**

## **1. The question**

Imagine a 10-second video. A goat stands in a field and bleats. Behind
the camera, the person filming laughs. You hear two sounds, but you can
see the source of only one.

|                 |                                     |                      |
|:---------------:|:-----------------------------------:|:--------------------:|
|    **Sound**    |   **Can you see what makes it?**    |    **We call it**    |
|  Goat bleating  |   Yes, the goat is in the picture   | **On-screen** sound  |
| People laughing | No, the person is behind the camera | **Off-screen** sound |

Now think about an AI model that creates sound for silent video. These
are called **video-to-audio (V2A)** models. They learn by studying many
thousands of videos like this one. From our goat clip the model learns a
wrong lesson: "when I see a goat in a field, I should also add
laughter."

Later, when the model makes sound for a new goat video, it may add
laughter that nobody asked for. We call this a **hallucination**: a
sound that has no reason to be there. An earlier study estimated that
about half of the clips in VGGSound \[1\], the most common training set,
contain some off-screen sound \[3\], so this is not a rare case.

**Our goal**

Build a tool that takes a video and **automatically finds which sounds
are off-screen**, then removes them. The result is a cleaner set of
videos for training V2A models.

## **2. Overall Structure**

The work has two stages. This document is mostly about Stage 1, because
Stage 1 is the part we design and train ourselves.

|  |  |  |  |
|:--:|:--:|:--:|:--:|
| **Stage** | **Question it answers** | **Goat example** | **Do we train it?** |
| **Stage 1: Find** | Which sounds in this clip are off-screen? | Answer: "people laughing" | Yes. This is our main work. |
| **Stage 2: Remove** | Can we take that sound out of the audio? | Output: the same clip with only the goat | No. We use existing tools. |

Stage 1 gives a name ("people laughing"). Stage 2 uses that name to cut
the sound out. If Stage 1 is wrong, Stage 2 removes the wrong thing, so
Stage 1 has to be careful.

## **3. Terminology**

|  |  |
|:--:|:--:|
| **Word** | **Plain meaning** |
| Clip | One short video with its sound. Ours are about 10 seconds. |
| Class | One kind of sound from a fixed list, such as "goat bleating" or "people laughing". Our list has **309 classes**. It comes from the VGGSound dataset \[1\]. |
| Label | The correct answer for a clip, written by a person. Example: "this clip contains goat bleating". |
| Model | A program that learns from examples instead of following hand-written rules. |
| Training | The period when the model studies examples that come with correct answers and slowly improves. |
| Inference | Using the finished model on a new clip. There are no correct answers available at this point. |
| Encoder | A ready-made model that turns video, sound, or text into lists of numbers. We use one called **PE-AV** \[4\], from Meta. |
| Embedding | The list of numbers an encoder produces. Things with similar meaning get similar numbers. The video of a goat and the words "goat bleating" end up close together. |
| Frozen / trained | Frozen parts stay exactly as we received them. Trained parts are the small new pieces that learn during our project. |
| Loss | One number that says how wrong the model's answers were. Training tries to make it smaller. |
| Dataset | A large collection of clips. **VGGSound** \[1\] is the big collection. **VGGSounder** \[2\] is a part of it where people carefully re-checked every label. |

## 

## 

## **4. Stage 1**

The diagram shows the whole of Stage 1. Read it from top to bottom.
Purple boxes are frozen (ready-made). Green boxes are the parts we
train. The steps below follow the diagram.

<img src="figures/stage1_overview.png"
style="width:4.97247in;height:7.30729in" />

*Figure 1. Stage 1. Solid arrows: used in training and in inference.
Dashed arrows: inference only. Orange arrows: loss, training only. A =
audible, V = visible, S = in sync.*

### **Step 1. Three things go in**

|  |  |  |
|:--:|:--:|:--:|
| **Input** | **Goat example** | **What kind of data** |
| Video | 10 seconds of a goat in a field | 300 pictures (30 per second) |
| Audio | Bleating plus laughter, mixed together | One sound wave, 10 seconds long |
| Class names | "goat bleating", "people laughing", ... | 309 short pieces of text. **The same list for every clip.** |

The class names are not information about this clip. They are the full
list of sounds the model knows about. Think of them as the **309
questions on a test paper**. Every clip gets the same paper.

### **Step 2. Encoders turn everything into numbers**

A computer cannot compare a picture with a sound directly. The PE-AV
encoders \[4\] translate all three inputs into the same "language" of
numbers, so they can be compared.

- **Video encoder**: 300 pictures become 300 rows of numbers. Each row
  describes what is visible at that moment.

- **Audio encoder**: the sound wave becomes 250 rows of numbers (25 per
  second). Each row describes what is audible at that moment.

- **Text encoder**: each of the 309 class names becomes one row of
  numbers. We do this once and save the result, because the list never
  changes.

- **AV fusion encoder**: looks at the video rows and the audio rows
  together, moment by moment. Its output describes how picture and sound
  relate over time.

All four are frozen. Meta trained them on about 100 million clips, which
we could never do ourselves. We only borrow them.

### **Step 3. Decoders ask three questions about every class**

This is the part we train. For each of the 309 classes, the model asks
three separate questions. Each question has its own small module (a
"decoder") that is allowed to look at only one kind of evidence. The
idea of using class names as questions comes from earlier work on image
classification \[5, 6\].

|  |  |  |  |
|:--:|:--:|:--:|:--:|
| **Module** | **Question for class "X"** | **Allowed to look at** | **Short name** |
| Audio decoder | Can I **hear** X? | Audio only | A (audible) |
| Video decoder | Can I **see** something that makes X? | Video only | V (visible) |
| Sync decoder | Is the thing I see making the sound **right now**? | Fused audio + video | S (in sync) |

Why keep them apart? If the "hear" module could also see the picture, it
could cheat: "there is a goat in the picture, so there is probably a
bleat." Separation forces each module to answer honestly from its own
evidence.

### **Step 4. Heads turn the answers into probabilities**

Each decoder is followed by a very small "head" that outputs a number
between 0 and 1. Near 1 means "yes", near 0 means "no". With 309 classes
and 3 questions we get a table of **309 × 3 numbers** for every clip.
For the goat clip, three rows of that table look like this:

|                 |                  |                 |                  |
|:---------------:|:----------------:|:---------------:|:----------------:|
|    **Class**    | **A (hear it?)** | **V (see it?)** | **S (in sync?)** |
|  goat bleating  |       0.97       |      0.95       |       0.92       |
| people laughing |       0.91       |      0.04       |       0.03       |
| playing guitar  |       0.02       |      0.01       |       0.01       |
|   …and so on    |        …         |        …        |        …         |

The other 306 rows look like the guitar row: all close to zero.

**You should now be able to say:** "The model asks the same 309
questions about every clip. For each one it answers three things: can I
hear it, can I see it, and do the two match in time."

## **5. How the model learns**

Training works like practice tests with an answer key. The model
answers, we compare with the key, and the model adjusts a little. This
repeats many thousands of times.

1.  Show the model a clip.

2.  The model fills in its 309 × 3 table.

3.  Compare each number with the correct answer (0 or 1).

4.  Compute the **loss**: the more wrong and the more confident, the
    larger the penalty. The specific formula is called binary
    cross-entropy (BCE). It is the standard choice for yes/no questions.

5.  Adjust the green modules slightly so the loss gets smaller. The
    purple modules do not change.

### **Where the answer key comes from**

|  |  |  |
|:--:|:--:|:--:|
| **Column** | **Source of correct answers** | **Goat example** |
| A and V | **People.** In VGGSounder \[2\], annotators marked every sound in a clip as audible, visible, or both. | goat: A = 1, V = 1. laughing: A = 1, V = 0. |
| All other classes | If a class is not marked for the clip, its answers are 0. | guitar: A = 0, V = 0. |
| S | **Nobody wrote these.** We have to create them ourselves. See below. | goat: S = 1. laughing: S = 0. |

### **How we make the sync answers ourselves**

No dataset tells us whether a visible thing is the one making the sound
at this moment. So we build examples where we already know the answer
because we made them. This trick is borrowed from earlier work on
audio-visual synchronization \[7, 8\].

|  |  |  |
|:--:|:--:|:--:|
| **Example type** | **How we make it** | **Correct S** |
| Matching | Take a clip where the sound is marked both audible and visible. Leave it unchanged. | 1 |
| Shifted in time | Same clip, but slide the audio a few seconds so the goat's mouth and the bleat no longer line up. | 0 |
| Swapped | Keep the video of our goat, replace the audio with a bleat from a different goat video. | 0 |

The swapped case is the important one. The goat is visible and a bleat
is audible, yet this goat is not making this bleat. That is exactly the
situation "I see one, I hear one, but they do not belong together."

To measure this, **we need to label a small real test set by hand** (see
Section 8).

## **6. How the model decides**

After training, we give the model a new clip with no answer key. It
fills in the 309 × 3 table, and a simple fixed rule reads the table.

> **Decision rule**
>
> A sound is **off-screen** if we can hear it (A is high) **and** either
> we cannot see its source (V is low) or the source we see is not the
> one making it (S is low).

|  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|
| **Situation** | **A** | **V** | **S** | **Decision** |
| Goat bleats in the picture | 0.97 | 0.95 | 0.92 | On-screen. Keep. |
| Laughter, nobody in the picture | 0.91 | 0.04 | 0.03 | Off-screen. Send to Stage 2. |
| Laughter, a person is in the picture but is not laughing | 0.91 | 0.88 | 0.10 | Off-screen. Only the S column catches this. |
| Guitar (not in the clip at all) | 0.02 | 0.01 | 0.01 | Nothing there. Ignore. |
| Unclear case | 0.55 | 0.50 | 0.45 | Not sure. Skip the clip. |

The last row matters. Removing a sound that should stay damages the
clip. So when the numbers are in the middle, the model says "I am not
sure" and we leave the clip out, instead of guessing. We accept losing
some clips to keep the remaining ones trustworthy.

## **7. Stage 2 in brief**

Stage 2 receives the audio and the off-screen names from Stage 1. It
uses only existing tools, so nothing is trained here.

|  |  |  |  |
|:--:|:--:|:--:|:--:|
| **\#** | **Tool** | **What it does** | **Goat example** |
| 1 | Stem separator \[10\] | Splits the audio into speech, music and effects | Laughter and bleat both land in "effects" |
| 2 | PE-A-Frame \[4\] | Finds when a named sound happens | "people laughing": seconds 3 to 6 |
| 3 | SAM Audio \[9\] | Pulls out the named sound; gives back the target and the rest | Target: laughter. Rest: goat only. |
| 4 | Checker | Confirms the laughter is gone and the goat is intact | Pass: keep the clip. Fail: drop it. |

The final output is the goat video with only the goat sound. The removed
laughter is also saved, because it is useful for a later part of the
research.

<img src="figures/stage2_overview.png"
style="width:3.53344in;height:4.00521in" />

## **8. Evaluation Plan**

We measure three things, in this order:

1.  **Stage 1:** Does the model find the right off-screen sounds?

2.  **Stage 2:** When we remove a sound, is only that sound gone?

3.  **Later (after this project):** Do V2A models trained on our cleaned
    clips add fewer unwanted sounds?

**One rule for every test.** We test only on clips the model never saw
during training. We split the data **by video** before training and do
not open the test part until the end. Otherwise the scores would look
better than they really are.

**What we test on**

|  |  |  |  |
|----|----|----|----|
| Name | What it is | Size | Correct answers come from |
| **Test-A/V** | Held-out part of VGGSounder \[2\] | about 1,500 clips | People (audible / visible marks) |
| **Test-Sync** | Clips where a sound is both heard and seen, labeled by us | 200 to 300 clips | Us, by hand (see Section 8) |
| **Test-Mix** | An on-screen clip with an off-screen sound from another clip added on top | about 200 clips | Known, because we mixed them ourselves |
| **Test-Listen** | Real clips after Stage 2 | about 50 clips | Our ears |

Why do we need Test-Mix? For real clips, nobody has the “clean” version
without the laughter, so we cannot check exactly how good the removal
was. When we mix the laughter in ourselves, we keep the original
goat-only audio and can compare.

## **9. What we build first**

We build in small versions so that we always have something that works.

|  |  |  |
|:--:|:--:|:--:|
| **Version** | **What it is** | **Why** |
| v0 | No training. Compare the PE-AV numbers for video, audio and class names directly. | Shows in a few days whether the idea works at all. |
| v1 | Train the Audio and Video decoders (A and V columns). | Uses only human-written answers. Catches "heard but not seen", which is the common case. |
| v2 | Add the Sync decoder (S column). | Catches "seen but not the source". Needs our hand-labeled test set. |

## **10. Risks and open questions**

|  |  |
|:--:|:--:|
| **Risk** | **What we do about it** |
| A sound outside the 309 classes cannot be found. | Accept this for the project. Report how often it happens. |
| The sync answers are artificial and may not match real cases. | Measure on the hand-labeled test set. If it fails, report v1 only. |
| Small or far-away sources may be missed by the video encoder. | Check in error review. A more detailed video input is possible later. |
| Continuous sounds (wind, music) have no clear start, so time-shifting teaches nothing. | Use only the swapped examples for these classes. |
| We must not test on clips the model studied. | Split the data by video before training. Lock the test part away. |

## **References**

Each entry says in one line why it matters for this project.

**Datasets**

1.  Chen et al., "VGGSound: A Large-scale Audio-Visual Dataset" (ICASSP
    2020). The big video collection and the source of our 309 class
    names.
    [<u>arxiv.org/abs/2004.14368</u>](https://arxiv.org/abs/2004.14368)

2.  Zverev et al., "VGGSounder: Audio-Visual Evaluations for Foundation
    Models" (ICCV 2025). The re-checked labels that say, for each sound,
    audible / visible / both. Our answer key for A and V.
    [<u>arxiv.org/abs/2508.08237</u>](https://arxiv.org/abs/2508.08237)
    · [<u>project page</u>](https://vggsounder.github.io/) ·
    [<u>code</u>](https://github.com/Bizilizi/VGGSounder)

**The problem**

3.  The Insertion Hallucination study (2025), which introduced the
    HALCON method. Measures how often V2A models add sounds with no
    visible source, and reports the "about half of VGGSound" estimate.
    [<u>arxiv.org/abs/2510.08078</u>](https://arxiv.org/abs/2510.08078)

**Tools we borrow**

4.  "PE-AV" (Meta, 2025). The frozen encoders in Stage 1, and PE-A-Frame
    in Stage 2.
    [<u>arxiv.org/abs/2512.19687</u>](https://arxiv.org/abs/2512.19687)

5.  "SAM Audio" (Meta, 2025). The tool that pulls a named sound out of a
    mixture in Stage 2.
    [<u>arxiv.org/abs/2512.18099</u>](https://arxiv.org/abs/2512.18099)

6.  Watcharasupat et al., "A Generalized Bandsplit Neural Network for
    Cinematic Audio Source Separation" (IEEE OJSP 2024). Splits audio
    into dialogue, music and effects.
    [<u>arxiv.org/abs/2309.02539</u>](https://arxiv.org/abs/2309.02539)

**Ideas we build on**

5.  Ridnik et al., "ML-Decoder: Scalable and Versatile Classification
    Head" (2021). Using class names as questions to a decoder.
    [<u>arxiv.org/abs/2111.12933</u>](https://arxiv.org/abs/2111.12933)
    · [<u>code</u>](https://github.com/Alibaba-MIIL/ML_Decoder)

6.  Liu et al., "Query2Label: A Simple Transformer Way to Multi-Label
    Classification" (2021). The same idea, earlier and simpler.
    [<u>arxiv.org/abs/2107.10834</u>](https://arxiv.org/abs/2107.10834)

7.  Iashin et al., "Synchformer: Efficient Synchronization from Sparse
    Cues" (ICASSP 2024). Learning sync from time-shifted audio.
    [<u>arxiv.org/abs/2401.16423</u>](https://arxiv.org/abs/2401.16423)

8.  Luo et al., "Diff-Foley: Synchronized Video-to-Audio Synthesis with
    Latent Diffusion Models" (NeurIPS 2023). Uses shifted and swapped
    audio as "not matching" examples.
    [<u>arxiv.org/abs/2306.17203</u>](https://arxiv.org/abs/2306.17203)
    · [<u>project page</u>](https://diff-foley.github.io/)
