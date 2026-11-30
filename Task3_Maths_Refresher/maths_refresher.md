# SDM TECHNOLOGY

## AI/ML ENGINEER INTERNSHIP

### WEEK 1 - MATHEMATICS REFRESHER

**Intern Name:** Chandrakala  

**Organization:** SDM Technology Pvt. Ltd.  

**Topics Covered:** Vectors, Matrices, Probability, Gradient Intuition and Gradient Descent

---

## 1. VECTORS

### 1.1 Introduction

A vector is an ordered collection of numerical values. Each value represents one component of that vector. Vectors are useful in machine learning because they allow information such as student marks, customer details and image features to be represented numerically.

For example:

A = [2, 3]

This is a two-dimensional vector containing two values.

### 1.2 Vector Addition

Vector addition is performed by adding the corresponding elements of two vectors. Both vectors must have the same number of components.

Example:

A = [2, 3]

B = [4, 1]

A + B = [2 + 4, 3 + 1]

Result = [6, 4]

### 1.3 Scalar Multiplication

Scalar multiplication means multiplying every component of a vector by the same number.

Example:

A = [2, 3]

Scalar value = 3

3 × A = [3 × 2, 3 × 3]

Result = [6, 9]

### 1.4 Magnitude of a Vector

The magnitude represents the length or size of a vector. It is calculated using the square root of the sum of the squares of its components.

Formula:

Magnitude = √(a1² + a2²)

Example:

A = [3, 4]

Magnitude = √(3² + 4²)

= √(9 + 16)

= √25

Result = 5

### 1.5 Dot Product

The dot product combines two vectors into a single numerical value. It is calculated by multiplying corresponding components and adding the results.

Example:

A = [2, 3]

B = [4, 1]

A · B = (2 × 4) + (3 × 1)

= 8 + 3

Result = 11

**Importance in Machine Learning**

- Represents numerical features of datasets.

- Helps calculate similarity between data points.

- Is used in prediction models and neural networks.

- Supports calculations involving model weights.

---

## 2. MATRICES

### 2.1 Introduction

A matrix is a collection of numerical values arranged in rows and columns. Matrices are widely used in machine learning to organize large datasets and perform calculations efficiently.

Example:

A =
[1  2]
[3  4]

The matrix contains two rows and two columns. Therefore, its dimension is 2 × 2.

### 2.2 Matrix Addition

Matrix addition is performed by adding the elements occupying the same positions in two matrices. Both matrices must have identical dimensions.

Example:

A =
[1  2]
[3  4]

B =
[5  6]
[7  8]

A + B =
[1+5  2+6]
[3+7  4+8]

Result =
[6   8]
[10  12]

### 2.3 Matrix Multiplication

Matrix multiplication is performed by multiplying each row of the first matrix with each column of the second matrix.

Example:

A =
[1  2]
[3  4]

B =
[5  6]
[7  8]

For the first row and first column:

(1 × 5) + (2 × 7) = 19

For the first row and second column:

(1 × 6) + (2 × 8) = 22

For the second row and first column:

(3 × 5) + (4 × 7) = 43

For the second row and second column:

(3 × 6) + (4 × 8) = 50

Result =
[19  22]
[43  50]

The number of columns in the first matrix must equal the number of rows in the second matrix for multiplication to be possible.

### 2.4 Transpose of a Matrix

The transpose operation changes the arrangement of a matrix by converting its rows into columns.

Example:

Original matrix:

A =
[1  2]
[3  4]

Transposed matrix:

Aᵀ =
[1  3]
[2  4]

**Importance in Machine Learning**

- Stores datasets in a structured numerical format.

- Helps perform calculations in neural networks.

- Represents model weights and input features.

- Supports efficient numerical operations.

---

## 3. PROBABILITY

### 3.1 Introduction

Probability is a branch of mathematics used to measure the possibility of an event occurring. Its value lies between 0 and 1.

- Probability 0 indicates that an event cannot occur.

- Probability 1 indicates that an event is certain.

- A value between 0 and 1 represents the likelihood of an event.

### 3.2 Basic Probability

When all possible outcomes are equally likely, probability is calculated by dividing the number of favourable outcomes by the total number of possible outcomes.

Formula:

P(A) = Favourable outcomes / Total possible outcomes

Example:

Consider rolling a fair six-sided die. Find the probability of getting the number 4.

Favourable outcomes = 1

Total possible outcomes = 6

P(4) = 1 / 6

Result = 0.1667 approximately.

### 3.3 Complementary Events

The complement of an event represents the possibility that the event does not occur.

Formula:

P(Not A) = 1 - P(A)

Example:

Suppose the probability of rain on a particular day is 0.3.

Probability of no rain:

P(No rain) = 1 - 0.3

Result = 0.7

### 3.4 Independent Events

Two events are independent when the occurrence of one does not change the probability of the other.

For independent events:

P(A and B) = P(A) × P(B)

Example:

Consider tossing two fair coins. Find the probability that both coins show heads.

Probability of heads on the first coin = 1/2

Probability of heads on the second coin = 1/2

P(Both heads) = 1/2 × 1/2

Result = 1/4

### 3.5 Conditional Probability

Conditional probability calculates the likelihood of an event when another event is already known to have occurred.

Formula:

P(A given B) = P(A and B) / P(B)

Here, P(B) must be greater than zero.

Example:

A card is selected from a standard deck. Suppose we already know that it is a face card. Find the probability that it is a king.

Number of face cards = 12

Number of kings = 4

P(King given face card) = 4/12

Result = 1/3

**Importance in Machine Learning**

- Helps estimate the likelihood of different outcomes.

- Supports classification algorithms.

- Is used in spam detection and prediction systems.

- Forms the mathematical foundation of Bayesian methods.

---

## 4. GRADIENT INTUITION

### 4.1 Introduction

A gradient describes how a mathematical function changes with respect to its input variables. It provides information about the direction in which a function increases most rapidly.

In machine learning, gradients are important because they help algorithms adjust their parameters to reduce prediction errors.

### 4.2 Understanding Derivatives

A derivative measures the rate at which a function changes at a particular point.

Consider the function:

f(x) = x²

Its derivative is:

f'(x) = 2x

When x = 3:

f'(3) = 2 × 3

Result = 6

This means that the slope of the function at x = 3 is 6.

### 4.3 Gradient of a Function with Multiple Variables

When a function contains more than one variable, its gradient consists of partial derivatives with respect to each variable.

Consider:

f(x, y) = x² + y²

Its gradient is:

Gradient = [2x, 2y]

At the point (2, 3):

Gradient = [2 × 2, 2 × 3]

Result = [4, 6]

This vector indicates the direction of the steepest increase at that point.

### 4.4 Gradient Descent

Gradient descent is an optimization technique used to find parameter values that minimize a function. In machine learning, it is commonly used to reduce the loss produced by a model.

The method updates the current parameter by moving in the opposite direction of the gradient.

Update formula:

New value = Old value - (Learning rate × Gradient)

Where:

- Old value represents the current parameter.

- Learning rate controls the size of each update.

- Gradient indicates the direction and rate of change.

Example:

Consider the function:

f(x) = x²

Initial parameter value = 3

Learning rate = 0.1

Gradient = 2x = 6

Applying the update:

New value = 3 - (0.1 × 6)

New value = 3 - 0.6

Result = 2.4

The parameter changes from 3 to 2.4, moving closer to the minimum point at x = 0.

By repeating this process, the parameter can gradually approach the minimum.

**Importance in Machine Learning**

- Helps train machine learning models.

- Reduces the loss function.

- Updates weights and other model parameters.

- Is an important part of neural network training.

---

## 5. OVERALL SUMMARY

The four mathematical topics discussed in this document provide an important foundation for understanding artificial intelligence and machine learning.

| Topic | Main Purpose |

|---|---|

| Vectors | Represent numerical data and features |

| Matrices | Organize data and perform calculations |

| Probability | Estimate the likelihood of events |

| Gradients | Help optimize model parameters |

A basic understanding of these concepts makes it easier to study machine learning algorithms, understand how models learn from data and explore more advanced AI techniques.

---

**END OF WEEK 1 - MATHEMATICS REFRESHER**


