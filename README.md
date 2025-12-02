Adversarial Attacks on Intrusion Detection Systems

Author: Tarash Budhrani

Email: tbudhran@iu.edu

Course: SECURITY FOR NETWORKED SYSTEMS: Fall 25

Project Overview

This project addresses a critical vulnerability in modern network security: the susceptibility of Machine Learning-based Intrusion Detection Systems (IDS) to evasion attacks.

The objective was to engineer a functioning Deep Learning IDS and rigorously test its robustness against adversarial inputs. By implementing mathematical attack vectors (FGSM and PGD), this project demonstrates how attackers can manipulate network traffic features to bypass security filters. Finally, it implements adversarial training to harden the system against these threats.

Technical Components

Target System: A Neural Network-based IDS trained on high-dimensional traffic data.

Attack Vectors:

FGSM (Fast Gradient Sign Method): A rapid attack that modifies traffic features based on the model's loss gradient.

PGD (Projected Gradient Descent): An advanced, iterative attack that optimizes evasion while maintaining feature constraints.

Defense Mechanism: Adversarial Training (Robust Optimization) to improve model resilience.

File Structure

main_advanced.py: The primary execution script that runs the training, attack, and defense pipeline.

adversarial_lab.py: Contains the algorithms for generating adversarial network traffic.

neural_architectures.py: Defines the PyTorch neural network architecture used for detection.

traffic_generator.py: Simulates realistic, imbalanced network traffic datasets.

requirements.txt: Lists the necessary Python libraries.

How to Run

Install the dependencies:

pip install -r requirements.txt


Execute the experiment:

python main_advanced.py


Experimental Results

The program performs the following automated tests:

Baseline Evaluation: Measures IDS accuracy on clean, normal network traffic.

Vulnerability Assessment: Launches FGSM and PGD attacks to quantify the drop in detection rates.

Defense Implementation: Retrains the model using adversarial examples.

Robustness Verification: Re-evaluates the defended model to confirm it can now detect the attacks.
