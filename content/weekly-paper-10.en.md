+++
title = "Weekly Paper 10"
date = 2026-11-29
slug = "weekly-paper-10"
+++

## Question 1

An autonomous vehicle analyzes road images using a camera. Distinguishing whether pixels belong to cars, the road, or people is a different problem from distinguishing the car on the left and the car on the right as separate objects. How would you solve each of these problems?

### My answer

The first is about distinguishing between classes, while the second seems to require the ability to distinguish different cars within the same "car" class. These problems can be solved with semantic segmentation and instance segmentation, exactly as we learned.

Instance segmentation distinguishes not only the classes but also individual objects, even when they belong to the same class. This makes it possible to distinguish the car on the left from the car on the right, even though both are vehicles.
