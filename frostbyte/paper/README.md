# Transferring chiller fault diagnosis from RP-1043 to FrostByte with eight temperature sensors

*Research manuscript draft · ChillerScope · Retrospective laboratory study*

## Abstract

Can a fault detector trained on one water chiller recognize faults on another with limited local labels? We studied five shared operating states from ASHRAE RP-1043 and FrostByte. A classifier trained solely on RP-1043 flagged 993 of 1,000 healthy FrostByte readings. With ten target examples per class, pooling source and target observations yielded 92.79% mean macro F1 against 90.00% for a target-only tree ensemble on three held-out operating conditions. The gain varied with the conditions held out. We then studied whether mild reductions in condenser water flow led to actionable warnings. Combining water and refrigerant temperature checks increased the mean fraction correctly named **and** warned from 20.34% to 32.47% on repeat draws using 50 target training labels plus ten additional healthy examples. Mean healthy false alarms fell from 0.41% to 0.00% on that split. Eight of 1,335 individual condition evaluations exceeded 1%. Simulated temperature noise of 0.02 °C standard deviation raised the mean false alarm rate to 1.14% for a fixed example. Most mild cases remained unannounced. Repeated samples from one laboratory dataset measure sensitivity to training choices. Validation on fresh operating runs remains necessary.

## 1. Research questions and prior work

Different chillers can produce distinct temperatures in the same fault state. Transferring a fixed decision boundary may therefore change the meaning of an alarm. Prior work studied heterogeneous chillers using transfer component analysis and adaptive support vector machines. [Van de Sand, Corasaniti & Reiff-Stephan, 2021](https://doi.org/10.1016/j.conengprac.2021.104815)

We ask three questions.

1. How far does performance fall when a source-trained classifier encounters another chiller?
2. How much do source data help when the new machine has few labels and only temperature measurements?
3. Can we issue more correct warnings for the mildest condenser flow restriction while keeping false alarms below 1% of healthy observations?

Temperature differences carry information about heat transfer. Earlier studies examined diagnosis when measured water flows are unavailable and combined sensor values with residuals from models of normal operation. These ideas motivate testing more than one temperature signal before issuing an alarm. [Zheng & Chen, 2015](https://www.atlantis-press.com/proceedings/aiie-15/22182) · [Wang et al., 2023](https://www.mdpi.com/2227-9717/11/8/2323)

## 2. Data and study design

### Frozen system and external comparison

The [frozen RP-1043 implementation](https://github.com/madhav1431-create/dc-cooling-anomaly-detection/tree/6abe979bcbedffb6d1023dcb64258fb1106a2d74/rp1043_phase2) processes windows of 24 readings spanning roughly four minutes. It combines a primary detector, confirmation that accounts for gaps, and fault classification. The optional filtered trend detector changes the warning decision. Replay of the original recordings gives the following internal checks. A single fault can produce many windows.

| RP-1043 replay | Original | Optional filtered trend |
|---|---:|---:|
| Fault windows flagged | 1,080/1,266 | 1,109/1,266 |
| Fault windows correctly named | 916/1,266 | 938/1,266 |
| Healthy windows flagged | 0/423 | 0/423 |
| Healthy windows flagged on the reverse schedule | 11/213 | 7/213 |

FrostByte contains 5,000 randomly sampled steady states from an approximately 100 kW ammonia screw chiller. The five classes each contain 1,000 observations. They represent normal operation, reduced condenser water flow, reduced evaporator water flow, refrigerant leakage and non-condensable gases. Severity level 1 (SL1) is the lowest recorded severity for each fault. Condenser fouling and refrigerant overcharge are absent. The release lacks timestamps and several channels required by the frozen detector. Constructing sequences from row order would create artificial histories. [FrostByte dataset, R. van de Sand & J. Reiff-Stephan](https://doi.org/10.15771/1894) · [Van de Sand, doctoral thesis, 2021](https://art.torvergata.it/handle/2108/323763)

We therefore built a separate snapshot classifier. From the [RP-1043 release](https://doi.org/10.6084/m9.figshare.28435232.v1), we took the 13th reading of each eligible source window and converted temperatures to Celsius. The eight measurements are entering and leaving water temperatures for each heat exchanger, evaporating and condensing temperatures, and compressor suction and discharge temperatures. The initial Extra Trees classifier used those eight temperatures and nine derived differences and ratios. We trained it on 3,166 source snapshots and set a cutoff of 0.74315 (rounded) using 422 separate healthy source readings. We inspected the target schema, class counts and pooled ranges before scoring. No target data entered this fit or cutoff.

```mermaid
flowchart TD
    A["RP-1043 recordings"] --> B["Frozen temporal pipeline"]
    B --> C["Internal replay only"]
    A --> D["One snapshot per window"]
    D --> E["Source-only classifier"]
    E --> F["External check on all 5,000 FrostByte readings"]
    D --> G["Pooled source and target training"]
    H["FrostByte grouped by inlet temperatures"] --> G
    H --> I["Target-only controls"]
    I --> J["Compare label and sensor budgets"]
    G --> J
    G --> K["50 labels plus 10 healthy readings"]
    K --> L["v4 diagnosis and guarded warning"]
    L --> M["v5 revises only condenser flow warnings"]
    M --> N["Repeat with fixed settings and new training draws"]
```

*Figure 1. Study sequence.* The external check preceded all target adaptation. The subsequent experiments reuse the same target dataset.

### Operating conditions and outcomes

We assigned each reading to the nearest pair of evaporator and condenser water inlet setpoints. These groups approximate operating conditions. They do not identify independent runs.

| Main split | Inlet pairs in °C, evaporator first | Available readings |
|---|---|---:|
| Adaptation | (5, 23), (5, 33), (10, 28), (15, 23) | 2,379 |
| Reserve | (10, 33), (15, 28) | 997, including 249 healthy |
| Evaluation | (5, 28), (10, 23), (15, 33) | 1,624, including 288 healthy and 1,336 faulty |

Three further designs held out each inlet pair, each full evaporator inlet band or each full condenser inlet band in turn. Two other groups supplied reserve readings in each fold. We pooled held-out predictions once per reading within each rotation. The same observations recur across designs and random draws.

We scored five-class **macro F1** before warning suppression, giving each class equal weight. **Detection** counts any alarm among faulty readings. **False alarms** count any warning among healthy readings. **Correct mild warnings** require both an alarm and the correct diagnosis among *all* SL1 condenser flow cases, including those sent for review or missed. There were 73 such cases in the main evaluation. These percentages describe readings. The data cannot establish alarms per day or time to detection.

## 3. Transfer and sensor requirements

### Source-only transfer failed

| Same snapshot model | Source holdout | FrostByte, all rows |
|---|---:|---:|
| Faults detected | 235/845 | 3,379/4,000 |
| False alarms | 7/423 | 993/1,000 |
| Five-class macro F1 | 50.73% | 7.08% |
| Detection ROC AUC | 0.848 | 0.419 |

The apparently high target recall came with nearly universal alarms. On the smaller 1,624-reading evaluation split, macro F1 was 5.96%. Aligning feature covariances using the 2,379 unlabeled adaptation readings lifted it to 44.24%. We whitened the target and recolored it to the source distribution to retain the original classifier. This reverses the usual direction of the CORAL transform. A separate method using healthy target references reached 70.05%. [Sun, Feng & Saenko, 2016](https://arxiv.org/abs/1511.05547)

### Capacity measurements made flow faults easier

In the first supervised comparison (v2), each supervised target fit received the same 40 target examples per class, seed 42. Selection among supervised transfer candidates used the 997 labeled reserve readings, including 249 healthy readings for threshold setting. This stage required more labeled information than the 200 training examples alone.

| Five-class macro F1 | With capacities | Temperatures only | Loss in percentage points |
|---|---:|---:|---:|
| Target-only trees | 99.93% | 91.91% | 8.02 |
| Pooled trees | 99.71% | 94.04% | 5.68 |
| Target-only network | 100.00% | 94.04% | 5.96 |
| Fine-tuned network | 99.54% | 93.36% | 6.18 |

Dividing heat transfer rate by the corresponding water temperature difference estimates heat capacity rate in kW/K. Relative to a healthy reference, this quantity can reveal the experimental flow restriction. We used source flow meters for the corresponding source indicators. To test a more demanding deployment scenario, subsequent experiments excluded these channels. We did not vary capacity availability at lower budgets.

### Fewer labels, temperatures only

The v3 comparison held the reserve groups aside. Within each of ten draws, balanced subsets grew from one to 40 readings per class. We calculated ten thermal features, including superheat and approach ratios, with healthy reference values estimated separately for each machine. The 160-tree pooled model gave both machines equal total weight and balanced the classes within each machine. We compared a network with 32 and 16 hidden units trained for 68 target epochs from either random or pretrained weights. Additional controls used logistic regression directly or on fixed source network features.

| Target labels | Local trees | Pooled trees | Local net | Fine-tuned net | Local logistic | Frozen net + logistic |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 54.01 | **79.67** | 74.64 | 70.63 | 75.66 | 73.40 |
| 10 | 83.60 | **88.52** | 80.70 | 82.94 | 86.63 | 85.49 |
| 25 | 87.70 | **91.66** | 87.50 | 87.50 | 89.77 | 89.45 |
| 50 | 90.00 | **92.79** | 91.20 | 90.93 | 91.98 | 91.10 |
| 100 | 91.64 | 93.48 | 93.08 | 91.69 | **93.56** | 92.61 |
| 200 | 92.61 | 94.04 | 95.16 | 94.03 | **95.43** | 94.22 |

*Mean five-class macro F1 in percent. Local denotes training solely on FrostByte. Bold marks the largest mean in each row.*

With only five labels, each class has one example. The minimum leaf size of two limits the local tree model in this setting. At 50 labels, pooling beat local trees in nine of ten draws. The advantage narrowed when rotating inlet pairs (91.25% versus 91.00%) and reversed for evaporator bands (90.99% versus 91.62%). Condenser bands favored pooling (89.28% versus 88.42%). The pair comparison used three seeds and each band comparison used one. These findings support testing pooling at small budgets while retaining simple local controls.

## 4. From proposed diagnosis to warning

The combined v3 alarm used one minus the healthy score. Several plausible fault classes could together exceed 0.50 even when healthy ranked first. Requiring any single fault to exceed 0.50 reduced false alarms, which still exceeded the target.

**Guarded diagnosis and warnings (v4).** Five extra healthy examples joined ten healthy training examples to estimate normal condenser water temperature rise from evaporator water temperature drop, both water inlet temperatures and suction superheat. The model also assessed water and refrigerant temperature spans. A signed deviation from expected behavior supports a candidate diagnosis. Each tree score modifies its class evidence by a factor between 0.90 and 1.10. Evidence above 0.60 suggests a fault for review. Five separate healthy observations check the alarm limits. The guarded condenser threshold starts at 1.15 and accounts for healthy variability and bias.

**Revised condenser flow warnings (v5).** Reduced water flow can increase condenser water temperature rise at a given heat load. A second check measures whether refrigerant condensing temperature rises unexpectedly relative to entering condenser water temperature. It excludes the condenser water outlet reading but shares several other inputs with the first check. These signals are correlated. For a proposed condenser flow fault, the smaller of the adjusted signals must exceed a limit that increases with reference variability. An existing warning with evidence above 1.50 survives regardless. All proposed diagnoses and all other warning decisions stay fixed.

| Main comparison | Extra healthy | False alarms | Detection | Macro F1 | Mild named | Mild named and warned |
|---|---:|---:|---:|---:|---:|---:|
| v3 combined | 0 | 41.70% | 96.89% | 92.79% | 33.84% | 33.84% |
| v3 single fault | 0 | 7.78% | 93.85% | 92.79% | 33.84% | 27.26% |
| v4 sensitive | 10 | 1.14% | 96.08% | 96.95% | 71.21% | 31.73% |
| v4 guarded | 10 | 0.44% | 95.42% | 96.95% | 71.21% | 20.25% |
| v5 revised | 10 | 0.00% | 96.25% | 96.95% | 71.21% | 34.89% |

*Original draws. All fits used 50 labeled target training examples. For v4 and v5 each of ten training draws had ten orders of healthy reference and cutoff examples.*

The guarded design with **zero** extra healthy readings already averaged 0.42% false alarms and 19.18% correct mild warnings. Much of the gain came from the thermal checks and evidence limits. We chose ten extra examples retrospectively after comparing several budgets, including the originally planned 20. Review also has a cost. Under v4 and v5, 8.70% of healthy readings received a proposed fault label, including those that triggered an alarm.

Lowering the warning limit alone yielded 39.66% correct mild warnings but 1.91% false alarms. The refrigerant check alone achieved 49.08% and 0.31% respectively, yet its false alarms rose to 1.81% across condenser bands. The initial joint check reached 1.50% in its worst pooled condenser-band draw. Those results informed the final adjustments to the reference level and variability. This comparison is exploratory.

## 5. Repeat evaluation and sensitivity

We fixed the revised settings and drew new training samples. The main comparison paired 12 new seeds with five healthy sample orders each. Each rotation used three seeds and five orders. Each model pair saw the same evaluation readings.

| Repeat design | v4 correct mild warnings | v5 correct mild warnings | v4 false alarms | v5 false alarms | v5 detection |
|---|---:|---:|---:|---:|---:|
| Main | 20.34% | **32.47%** | 0.41% | 0.00% | 96.12% |
| Inlet pairs | 14.39% | 27.05% | 0.19% | 0.00% | 95.04% |
| Evaporator bands | 15.17% | 28.35% | 0.17% | 0.08% | 95.13% |
| Condenser bands | 15.66% | 30.03% | 0.23% | 0.03% | 95.27% |

Correct mild warnings improved in 53 of 60 main comparisons, tied in two and declined in five. The paired gain was **12.12 percentage points** using unrounded rates. We averaged the five orders per seed and resampled the 12 seed averages 20,000 times. The 95% percentile interval was **7.65 to 16.55 points**, conditional on these evaluation rows. Omitting each held-out inlet pair in turn gave gains ranging from 3.84 to 18.63 points. [Paired estimates](../validation/paired.csv)

Across 150 original and 105 repeat pooled evaluations, v5 stayed below 1% false alarms, with a maximum of 0.20%. Splitting these evaluations by individual inlet pair revealed eight breaches in 1,335 comparisons. The worst reached 2/128 (1.56%). Four breaches involved condenser flow and four involved the unchanged evaporator flow rule. The counts include repeated use of the same healthy observations.

### Measurement sensitivity

The saved example (seed 42, order 0) increased correct mild alarms from 14 to 21 out of 73, gaining nine and losing two. Healthy alarms fell from 2 to 0 out of 288. We kept this fit and both warning rules fixed and simulated independent, zero-mean Gaussian errors on every temperature, using 100 paired trials per noise level.

| Added standard deviation | v4 false alarms | v5 false alarms | v5 trials below 1% |
|---|---:|---:|---:|
| 0.01 °C | 0.64% | 0.22% | 97/100 |
| 0.02 °C | 0.99% | **1.14%** | 35/100 |
| 0.05 °C | 5.58% | 8.36% | 0/100 |

A fixed −0.10 °C offset on entering evaporator water temperature alone produced 31.25% false alarms under v5. With independent 5% loss of individual temperature values, rejecting incomplete readings left 66.36% coverage and 63.60% end-to-end fault detection. These are sensitivity tests. The dataset does not establish actual sensor error distributions. [Validation protocol and results](../validation/README.md) · [Stress test aggregates](../validation/stress.csv)

## 6. Limits and next experiment

- **Label cost.** Balanced sampling assumes that examples of each known fault can be identified. The reported budgets count observations per fit. Development of the thermal coefficients and reference offsets used additional healthy data from the original adaptation groups. Rotations reuse some of these conditions.
- **Repeated use of outcomes.** The initial source-only check tested another machine. All later choices benefited from familiarity with FrostByte. New training draws cannot measure generalization to another rig or independent operating runs.
- **Alarm uncertainty.** Even under independent Bernoulli sampling, zero alarms in 288 healthy observations gives a one-sided 95% upper bound of about 1.035%. Five healthy cutoff observations also provide very coarse rank information. The alarm rules are heuristic and have no distribution-free 1% guarantee. [Bates et al., 2023](https://doi.org/10.1214/22-AOS2244)
- **Operating scope.** The class proportions, controlled faults and steady states differ from field operation. The study cannot establish performance on simultaneous faults, transient loads, condenser fouling, warning persistence or early leakage over time.

The [independent evaluation plan](../validation/NEXT_STUDY.md) lists the sensor and labeling requirements. The next evaluation should lock sensor mappings, thresholds and the permitted calibration budget before collecting fresh runs. It should record sensor repeatability, timestamps, separate fault episodes and prolonged healthy periods across inlet bands. Report both false warnings per operating hour and the fraction of mild episodes correctly identified within a specified response time. Retain a separate outcome for unavailable measurements.

## 7. Conclusion

Pooling improved diagnosis most clearly at small label budgets on the main split. Local models remained competitive when more labels were available. Checking both water and refrigerant temperatures recovered some mild condenser flow warnings while reducing clean-data false alarms. Sensitivity to small sensor errors and the large fraction of missed mild cases limit the revised detector to research use. The frozen RP-1043 system remains unchanged.

## Supporting materials

- **Transfer and label budgets.** [Source-only results](../results/v1_transfer.json), [adaptation and capacity comparison](../results/v2_comparison.csv) and [temperature-only learning curves](../results/v3_learning_curves.csv).
- **Decision rules.** [Guarded diagnosis](../guarded.py), [water and refrigerant checks](../flow.py) and [adjustments for reference conditions](../robust.py).
- **Warning comparisons.** [Calibration budgets](../results/v4_guarded_comparison.csv), [candidate rules](../results/v5_comparison.csv), [refinements](../results/followup_comparison.csv) and [repeat evaluation](../results/fresh_comparison.csv).
- **Statistical checks.** [Paired resampling and sensor sensitivity](../validation/README.md).
