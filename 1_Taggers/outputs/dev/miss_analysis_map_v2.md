# Audio tagger misses on the dev subset

Rule: `PANNs >= 0.1 or BEATs >= 0.5`. Audible, mappable labels: **320** (plus 22 audible labels with no AudioSet class, not scored).

| Outcome | Labels | Share |
|---|---|---|
| hit | 229 | 71.6% |
| below threshold | 76 | 23.8% |
| no score | 15 | 4.7% |

## Recall by slice

| Slice | Labels | Recall | Below threshold | No score |
|---|---|---|---|---|
| on-screen (AV) | 194 | 0.73 | 46 | 7 |
| off-screen (A only) | 126 | 0.70 | 30 | 8 |
| clip has background_music | 69 | 0.48 | 29 | 7 |
| clip without background_music | 251 | 0.78 | 47 | 8 |
| clip has voice_over | 73 | 0.79 | 12 | 3 |
| clip without voice_over | 247 | 0.69 | 64 | 12 |
| clip has static_image | 38 | 0.68 | 12 | 0 |
| clip without static_image | 282 | 0.72 | 64 | 15 |

## Classes missed most often

| VGGSound class | Missed / total | Below thr. | No score | AudioSet classes in the map |
|---|---|---|---|---|
| people crowd | 4 / 7 | 3 | 1 | Crowd, Hubbub, speech noise, speech babble, Chatter |
| playing acoustic guitar | 3 / 3 | 3 | 0 | Acoustic guitar, Guitar, Strum, Plucked string instrument |
| bird chirping, tweeting | 2 / 15 | 2 | 0 | Chirp, tweet, Bird vocalization, bird call, bird song, Bird |
| bird squawking | 2 / 6 | 1 | 1 | Squawk, Bird, Bird vocalization, bird call, bird song |
| bouncing on trampoline | 2 / 2 | 1 | 1 | Boing, Bouncing |
| children shouting | 2 / 4 | 1 | 1 | Children shouting, Children playing, Shout, Yell |
| cricket chirping | 2 / 2 | 1 | 1 | Cricket |
| lathe spinning | 2 / 2 | 2 | 0 | Power tool, Whir |
| male singing | 2 / 7 | 2 | 0 | Male singing, Singing |
| orchestra | 2 / 2 | 2 | 0 | Orchestra, String section, Classical music |
| people eating | 2 / 5 | 1 | 1 | Chewing, mastication |
| people screaming | 2 / 3 | 2 | 0 | Screaming, Shout, Yell |
| playing drum kit | 2 / 5 | 2 | 0 | Drum kit, Drum, Snare drum, Bass drum, Percussion |
| playing synthesizer | 2 / 2 | 2 | 0 | Synthesizer, Keyboard (musical) |
| sea waves | 2 / 3 | 1 | 1 | Waves, surf, Ocean, Water |
| sloshing water | 2 / 2 | 2 | 0 | Slosh, Water, Liquid |
| splashing water | 2 / 3 | 2 | 0 | Splash, splatter, Water, Liquid |
| telephone bell ringing | 2 / 2 | 2 | 0 | Telephone bell ringing, Telephone, Ringtone |
| underwater bubbling | 2 / 2 | 2 | 0 | Gurgling, Water, Liquid |
| wind noise | 2 / 7 | 1 | 1 | Wind noise (microphone), Wind |
| air conditioning noise | 1 / 2 | 1 | 0 | Air conditioning |
| beat boxing | 1 / 1 | 1 | 0 | Beatboxing |
| cap gun shooting | 1 / 1 | 0 | 1 | Cap gun |
| car passing by | 1 / 3 | 1 | 0 | Car passing by, Car, Motor vehicle (road) |
| cat growling | 1 / 3 | 1 | 0 | Growling, Cat |
| cat hissing | 1 / 2 | 1 | 0 | Hiss, Cat |
| cell phone buzzing | 1 / 1 | 0 | 1 | Vibration |
| child singing | 1 / 1 | 1 | 0 | Child singing |
| chopping food | 1 / 1 | 1 | 0 | Chopping (food) |
| driving buses | 1 / 1 | 1 | 0 | Bus, Motor vehicle (road) |
| foghorn | 1 / 1 | 1 | 0 | Foghorn |
| lawn mowing | 1 / 1 | 1 | 0 | Lawn mower |
| metronome | 1 / 1 | 1 | 0 | Tick, Tick-tock |
| people cheering | 1 / 3 | 1 | 0 | Cheering, Crowd |
| people coughing | 1 / 1 | 1 | 0 | Cough |
| people eating noodle | 1 / 1 | 1 | 0 | Chewing, mastication |
| people finger snapping | 1 / 1 | 0 | 1 | Finger snapping |
| people giggling | 1 / 3 | 1 | 0 | Giggle, Laughter |
| people marching | 1 / 1 | 0 | 1 | Walk, footsteps |
| people shuffling | 1 / 1 | 1 | 0 | Shuffle |
| plastic bottle crushing | 1 / 1 | 1 | 0 | Crushing, Crumpling, crinkling |
| playing banjo | 1 / 1 | 1 | 0 | Banjo, Plucked string instrument |
| playing bass drum | 1 / 2 | 1 | 0 | Bass drum, Percussion, Drum |
| playing cello | 1 / 2 | 1 | 0 | Cello, Bowed string instrument |
| playing cymbal | 1 / 3 | 1 | 0 | Cymbal, Hi-hat, Percussion |
| playing electric guitar | 1 / 3 | 1 | 0 | Electric guitar, Guitar, Plucked string instrument |
| playing electronic organ | 1 / 2 | 1 | 0 | Electronic organ, Organ, Keyboard (musical) |
| playing marimba, xylophone | 1 / 1 | 1 | 0 | Marimba, xylophone, Mallet percussion, Percussion |
| playing piano | 1 / 4 | 1 | 0 | Piano, Keyboard (musical) |
| playing saxophone | 1 / 3 | 1 | 0 | Saxophone, Wind instrument, woodwind instrument |
| playing snare drum | 1 / 4 | 1 | 0 | Snare drum, Drum roll, Rimshot, Percussion, Drum |
| playing steel guitar, slide guitar | 1 / 1 | 1 | 0 | Steel guitar, slide guitar, Plucked string instrument, Guitar |
| playing tabla | 1 / 1 | 1 | 0 | Tabla, Percussion, Drum |
| playing timpani | 1 / 2 | 1 | 0 | Timpani, Percussion, Drum |
| playing tympani | 1 / 2 | 1 | 0 | Timpani, Percussion, Drum |
| playing violin, fiddle | 1 / 4 | 0 | 1 | Violin, fiddle, Bowed string instrument |
| pumping water | 1 / 1 | 1 | 0 | Pump (liquid), Water, Liquid |
| raining | 1 / 1 | 1 | 0 | Rain, Rain on surface, Raindrop, Water |
| singing bowl | 1 / 1 | 1 | 0 | Singing bowl |
| singing choir | 1 / 1 | 1 | 0 | Choir |
| sliding door | 1 / 1 | 1 | 0 | Sliding door |
| spraying water | 1 / 1 | 1 | 0 | Spray, Water, Liquid |
| swimming | 1 / 1 | 1 | 0 | Splash, splatter, Water, Liquid |
| tap dancing | 1 / 1 | 0 | 1 | Tap |
| typing on computer keyboard | 1 / 1 | 1 | 0 | Computer keyboard, Typing |
| vehicle horn, car horn, honking | 1 / 1 | 1 | 0 | Vehicle horn, car horn, honking, Toot |
| whale calling | 1 / 1 | 1 | 0 | Whale vocalization |
| wind rustling leaves | 1 / 2 | 0 | 1 | Rustling leaves, Wind |

## Every miss: best score of its own classes, and what fired instead

| Clip | Label | Mod. | Outcome | Best own class (PANNs / BEATs) | Fired instead |
|---|---|---|---|---|---|
| qC9C5ejBrzg_000126 | air conditioning noise | AV | below threshold | Air conditioning (0.00 / 0.01) | Vehicle, Car, Outside, urban or manmade, Outside, rural or natural |
| iDs0Tv7ldss_000022 | beat boxing | AV | below threshold | Beatboxing (0.00 / 0.37) | Speech |
| PIgWwkS9HSU_000090 | bird chirping, tweeting | A | below threshold | Bird (0.00 / 0.05) | Speech, Ocean, Waves, surf, Wind noise (microphone) |
| ncHAOlb2wgw_000019 | bird chirping, tweeting | A | below threshold | Bird (0.02 / 0.07) | Speech, Animal, Domestic animals, pets, Dog |
| xohOGGDgwZ8_000024 | bird squawking | AV | below threshold | Bird (0.00 / 0.08) | Speech, Fowl, Squeal, Vehicle |
| PG9ZRfO9cGI_000003 | bouncing on trampoline | AV | below threshold | Bouncing (0.01 / 0.01) | Speech, Music, Thump, thud, Slam |
| MnGVz1Xu4L4_000046 | car passing by | AV | below threshold | Car (0.02 / 0.04) | Train, Railroad car, train wagon, Rail transport, Train wheels squealing |
| 70CtvdsGQf4_000002 | cat growling | AV | below threshold | Cat (0.03 / 0.41) | Speech, Crowd, Snort |
| 70CtvdsGQf4_000002 | cat hissing | AV | below threshold | Cat (0.03 / 0.41) | Speech, Crowd, Snort |
| 1uhuVsFGe6E_000050 | child singing | AV | below threshold | Child singing (0.01 / 0.11) | Speech, Music, Children playing, Child speech, kid speaking |
| vJP_nF_iH_k_000226 | children shouting | AV | below threshold | Children playing (0.01 / 0.05) | Speech, Child speech, kid speaking, Animal, Inside, small room |
| OZYy9dr0kGU_000023 | chopping food | AV | below threshold | Chopping (food) (0.00 / 0.06) | Speech |
| INQWH7mOGeQ_000030 | cricket chirping | A | below threshold | Cricket (0.03 / 0.07) | Speech, Animal, Snake, Outside, rural or natural |
| -3z5mFRgbxc_000030 | driving buses | AV | below threshold | Bus (0.03 / 0.46) | Speech, Vehicle, Car, Outside, urban or manmade |
| 9--lmruxKJY_000011 | foghorn | A | below threshold | Foghorn (0.03 / 0.35) | Speech, Waves, surf, Wind noise (microphone), Wind |
| 4DKN1qAMQig_000021 | lathe spinning | AV | below threshold | Power tool (0.01 / 0.33) | Music, Vehicle, Light engine (high frequency), Car |
| HQSHJVH2x4w_000024 | lathe spinning | AV | below threshold | Power tool (0.05 / 0.16) | Wood, Sawing, Splinter |
| IHg3nrJZQ1I_000100 | lawn mowing | AV | below threshold | Lawn mower (0.02 / 0.02) | Speech, Sewing machine, Engine starting, Engine |
| 1uhuVsFGe6E_000050 | male singing | A | below threshold | Singing (0.07 / 0.16) | Speech, Music, Children playing, Child speech, kid speaking |
| iDs0Tv7ldss_000022 | male singing | AV | below threshold | Male singing (0.00 / 0.20) | Speech |
| C4GudvmdUHI_000237 | metronome | A | below threshold | Tick-tock (0.00 / 0.02) | Speech, Dishes, pots, and pans, Cutlery, silverware |
| cm62raVagEE_000060 | orchestra | A | below threshold | Orchestra (0.05 / 0.02) | Music, Theme music, Television, Musical instrument |
| 5bsUYmXIgMA_000000 | orchestra | AV | below threshold | Orchestra (0.03 / 0.13) | Music, Video game music |
| SAFlijpaj0Q_000024 | people cheering | A | below threshold | Crowd (0.00 / 0.03) | Speech, Animal, Vehicle, Outside, rural or natural |
| hLCA2KW9dC8_000002 | people coughing | AV | below threshold | Cough (0.00 / 0.06) | Gargling, Speech, Slap, smack |
| VulCKZgWspc_000080 | people crowd | AV | below threshold | Crowd (0.01 / 0.03) | Speech, Vehicle, Car, Race car, auto racing |
| NmoWSjzMwoo_000061 | people crowd | A | below threshold | Chatter (0.00 / 0.03) | Speech, Music |
| PG9ZRfO9cGI_000003 | people crowd | A | below threshold | Crowd (0.00 / 0.02) | Speech, Music, Thump, thud, Slam |
| Y8JWmw7VjtI_000317 | people eating | AV | below threshold | Chewing, mastication (0.08 / 0.11) | Speech |
| Y8JWmw7VjtI_000317 | people eating noodle | AV | below threshold | Chewing, mastication (0.08 / 0.11) | Speech |
| SAFlijpaj0Q_000024 | people giggling | A | below threshold | Laughter (0.00 / 0.01) | Speech, Animal, Vehicle, Outside, rural or natural |
| 4jucrVBcSGI_000020 | people screaming | AV | below threshold | Shout (0.06 / 0.13) | Music, Crowd, Children shouting, Singing |
| bJwLvaMole4_000061 | people screaming | AV | below threshold | Screaming (0.01 / 0.03) | Speech, Music, Children playing, Splash, splatter |
| SAFlijpaj0Q_000024 | people shuffling | AV | below threshold | Shuffle (0.00 / 0.05) | Speech, Animal, Vehicle, Outside, rural or natural |
| Us9BSO3TeLw_000084 | plastic bottle crushing | AV | below threshold | Crushing (0.00 / 0.04) | Music, Speech, Water tap, faucet, Water |
| MD0CPX2w7-0_000021 | playing acoustic guitar | AV | below threshold | Guitar (0.06 / 0.08) | Music, Singing |
| aDKmQyQPjGQ_000000 | playing acoustic guitar | AV | below threshold | Guitar (0.02 / 0.32) | Music, Organ, Boing, Electronic organ |
| sAL3qAUtF20_000001 | playing acoustic guitar | AV | below threshold | Guitar (0.01 / 0.08) | Music, Tambourine, Singing, Choir |
| 1uhuVsFGe6E_000050 | playing banjo | A | below threshold | Banjo (0.00 / 0.28) | Speech, Music, Children playing, Child speech, kid speaking |
| 5bsUYmXIgMA_000000 | playing bass drum | AV | below threshold | Drum (0.01 / 0.15) | Music, Video game music |
| cm62raVagEE_000060 | playing cello | A | below threshold | Bowed string instrument (0.01 / 0.01) | Music, Theme music, Television, Musical instrument |
| sgO17DWwtoY_000280 | playing cymbal | A | below threshold | Percussion (0.02 / 0.11) | Music |
| 4IZKViDklnM_000030 | playing drum kit | A | below threshold | Drum (0.02 / 0.16) | Music, Helicopter, Cacophony, Musical instrument |
| D8uaczGW2RE_000011 | playing drum kit | AV | below threshold | Drum (0.02 / 0.06) | Music, Guitar, Plucked string instrument, Musical instrument |
| 9JnCupgoSrc_000181 | playing electric guitar | A | below threshold | Guitar (0.03 / 0.19) | Music, Speech, Run, Outside, urban or manmade |
| si_IAMPOXlQ_000170 | playing electronic organ | A | below threshold | Keyboard (musical) (0.00 / 0.03) | Music, Timpani, Orchestra |
| hKcSZfv9gms_000001 | playing marimba, xylophone | A | below threshold | Percussion (0.00 / 0.10) | Music, Brass instrument, Trumpet, Cello |
| GO26Uzae8JI_000227 | playing piano | A | below threshold | Piano (0.06 / 0.13) | Music, Musical instrument, Singing, Lullaby |
| 6Pss1XmwkFU_000030 | playing saxophone | A | below threshold | Saxophone (0.00 / 0.14) | Music, Marimba, xylophone, Glockenspiel, Mallet percussion |
| si_IAMPOXlQ_000170 | playing snare drum | A | below threshold | Percussion (0.04 / 0.18) | Music, Timpani, Orchestra |
| MD0CPX2w7-0_000021 | playing steel guitar, slide guitar | AV | below threshold | Guitar (0.06 / 0.08) | Music, Singing |
| OWRq3B8Sd24_000240 | playing synthesizer | A | below threshold | Keyboard (musical) (0.00 / 0.32) | Music, Bagpipes, Saxophone, Wind instrument, woodwind instrument |
| Us9BSO3TeLw_000084 | playing synthesizer | A | below threshold | Keyboard (musical) (0.00 / 0.01) | Music, Speech, Water tap, faucet, Water |
| 5bsUYmXIgMA_000000 | playing tabla | AV | below threshold | Drum (0.01 / 0.15) | Music, Video game music |
| cm62raVagEE_000060 | playing timpani | A | below threshold | Drum (0.02 / 0.17) | Music, Theme music, Television, Musical instrument |
| cm62raVagEE_000060 | playing tympani | A | below threshold | Drum (0.02 / 0.17) | Music, Theme music, Television, Musical instrument |
| P1QoN7IyNiI_000030 | pumping water | AV | below threshold | Water (0.01 / 0.13) | Speech, Music |
| sKnCwuTOzwE_000053 | raining | AV | below threshold | Rain (0.01 / 0.24) | Speech, Vehicle, Boom, Engine |
| sKnCwuTOzwE_000053 | sea waves | AV | below threshold | Water (0.01 / 0.02) | Speech, Vehicle, Boom, Engine |
| lKTKLkLPwmI_000009 | singing bowl | A | below threshold | Singing bowl (0.00 / 0.20) | Whale vocalization, Music, Rowboat, canoe, kayak, Boat, Water vehicle |
| cm62raVagEE_000060 | singing choir | A | below threshold | Choir (0.00 / 0.07) | Music, Theme music, Television, Musical instrument |
| aZ3FpqWTJjQ_000160 | sliding door | AV | below threshold | Sliding door (0.00 / 0.05) | Speech, Train, Rail transport, Railroad car, train wagon |
| JVVbwIeoLxI_000271 | sloshing water | AV | below threshold | Liquid (0.00 / 0.04) | Speech, Waves, surf, Ocean, Boat, Water vehicle |
| lKTKLkLPwmI_000009 | sloshing water | AV | below threshold | Liquid (0.02 / 0.17) | Whale vocalization, Music, Rowboat, canoe, kayak, Boat, Water vehicle |
| MoWyfzqzZrk_000019 | splashing water | A | below threshold | Water (0.00 / 0.02) | Bird, Chirp, tweet, Bird vocalization, bird call, bird song, Vehicle |
| lKTKLkLPwmI_000009 | splashing water | AV | below threshold | Liquid (0.02 / 0.17) | Whale vocalization, Music, Rowboat, canoe, kayak, Boat, Water vehicle |
| P1QoN7IyNiI_000030 | spraying water | AV | below threshold | Water (0.01 / 0.13) | Speech, Music |
| lKTKLkLPwmI_000009 | swimming | AV | below threshold | Liquid (0.02 / 0.17) | Whale vocalization, Music, Rowboat, canoe, kayak, Boat, Water vehicle |
| AO4Rp4DQXCw_000358 | telephone bell ringing | AV | below threshold | Ringtone (0.04 / 0.43) | Music, Flute, Musical instrument |
| NmoWSjzMwoo_000061 | telephone bell ringing | AV | below threshold | Ringtone (0.00 / 0.03) | Speech, Music |
| _h_0T05F0aI_000590 | typing on computer keyboard | AV | below threshold | Computer keyboard (0.00 / 0.27) | Speech, Cat, Animal, Domestic animals, pets |
| ny0RU5o_A_4_000000 | underwater bubbling | AV | below threshold | Gurgling (0.03 / 0.29) | Whale vocalization, Vehicle |
| lKTKLkLPwmI_000009 | underwater bubbling | AV | below threshold | Liquid (0.02 / 0.17) | Whale vocalization, Music, Rowboat, canoe, kayak, Boat, Water vehicle |
| 9--lmruxKJY_000011 | vehicle horn, car horn, honking | A | below threshold | Vehicle horn, car horn, honking (0.05 / 0.08) | Speech, Waves, surf, Wind noise (microphone), Wind |
| nBM7eqh4C0Q_000055 | whale calling | AV | below threshold | Whale vocalization (0.00 / 0.02) | Music, Speech, Theremin |
| qC9C5ejBrzg_000126 | wind noise | A | below threshold | Wind noise (microphone) (0.06 / 0.20) | Vehicle, Car, Outside, urban or manmade, Outside, rural or natural |
| mm48vh_TmMI_000558 | bird squawking | AV | no score | — | Music, Smash, crash |
| 6Pss1XmwkFU_000030 | bouncing on trampoline | A | no score | — | Music, Marimba, xylophone, Glockenspiel, Mallet percussion |
| sgO17DWwtoY_000280 | cap gun shooting | AV | no score | — | Music |
| AO4Rp4DQXCw_000358 | cell phone buzzing | AV | no score | — | Music, Flute, Musical instrument |
| UPrYFfu-EXs_000130 | children shouting | A | no score | — | Speech, Fart |
| PIgWwkS9HSU_000090 | cricket chirping | A | no score | — | Speech, Ocean, Waves, surf, Wind noise (microphone) |
| D8uaczGW2RE_000011 | people crowd | A | no score | — | Music, Guitar, Plucked string instrument, Musical instrument |
| KIudjmj3ac4_000390 | people eating | AV | no score | — | Speech, Dishes, pots, and pans, Cutlery, silverware, Stir |
| dtjPWoaOz60_000450 | people finger snapping | AV | no score | — | — |
| 2EaYSObne7M_000369 | people marching | AV | no score | — | Music, Speech, Drum, Percussion |
| jQEi2K1fvRI_000263 | playing violin, fiddle | A | no score | — | Music, Speech, Mouse, Chirp, tweet |
| sAL3qAUtF20_000001 | sea waves | A | no score | — | Music, Tambourine, Singing, Choir |
| SAFlijpaj0Q_000024 | tap dancing | AV | no score | — | Speech, Animal, Vehicle, Outside, rural or natural |
| sKnCwuTOzwE_000053 | wind noise | A | no score | — | Speech, Vehicle, Boom, Engine |
| rOMU791E9zg_000230 | wind rustling leaves | A | no score | — | Music, Chicken, rooster, Fowl, Cluck |

## Audible labels with no AudioSet class (not scored)

- skiing: 2
- lip smacking: 2
- roller coaster running: 1
- playing washboard: 1
- sea lion barking: 1
- donkey, ass braying: 1
- golf driving: 1
- elk bugling: 1
- driving snowmobile: 1
- striking pool: 1
- slot machine: 1
- dinosaurs bellowing: 1
- scuba diving: 1
- playing castanets: 1
- hail: 1
- penguins braying: 1
- arc welding: 1
- playing tennis: 1
- people slurping: 1
- gibbon howling: 1
