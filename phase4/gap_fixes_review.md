# Draft fixes for the gap problems, for review (2026-12-17)

71 problems that base Qwen solved at least 5 of 10 times more often with tests than without. Nothing here is final: JB and SH approve, change or reject each one. Solve rates are from before these drafts.

How the drafts were written: say what the tests need and the old text left open, without saying how to compute it. Tests and references change only where they were wrong or a simple shortcut passed.

Write notes under a problem, or just list the numbers you disagree with. The drafts are already in `data/code_v2_draft/`, so a rejected one is put back.

Updated after JB's first notes (2026-12-17): a list problem and a tuple problem no longer count as copies, and descriptions do not repeat themselves or explain how to compute the answer.

All 30 drops proposed before are settled: 11 approved, 19 back in. Of those 19, 250, 394, 514 and 925 were then dropped from train because their list versions are in eval.

## First: 23 proposed drops from train, to prevent leakage into eval

Job 580041 ran every train reference on the tests of every eval problem it can be called on (78,292 pairs). 116 pairs passed; most are coincidences on three small tests. In these, the train solution really solves the eval problem. The eval problem always stays. These are still in the draft data.

### The same solution (16)

| Drop from train | Its description | Eval problem | Its description |
|---|---|---|---|
| 716 | Write a function to find the perimeter of a rombus. | 17 | Write a function that returns the perimeter of a square given its side length as input. |
| 189 | Write a python function to find the first missing positive number. | 34 | Write a python function to find the missing number in a sorted array. |
| 905 | Write a python function to find the sum of squares of binomial co-efficients. | 300 | Write a function to find the count of all binary sequences of length 2n such that sum of first n bits is same as sum of last n bits. |
| 293 | Write a function to find the third side of a right angled triangle. | 688 | Write a function to get the length of a complex number. |
| 112 | Write a python function to find the perimeter of a cylinder. | 654 | Write a function to find the perimeter of a rectangle. |
| 960 | Write a function to solve tiling problem. | 873 | Write a function to solve the fibonacci sequence. |
| 352 | Write a python function to check whether all the characters in a given string are unique. | 281 | Write a python function to check if the elements of a given list are unique or not. |
| 130 | Write a function to find the item with maximum frequency in a given list. | 937 | Write a function to find the most common character in a given string. |
| 29 | Write a python function to find the element occurring odd number of times. | 119 | Write a python function to find the element that appears only once in a sorted array. |
| 395 | Write a python function to find the first non-repeated character in a given string. | 119 | Write a python function to find the element that appears only once in a sorted array. |
| 296 | Write a python function to count inversions in an array. | 856 | Write a python function to find minimum adjacent swaps required to sort binary array. |
| 45 | Write a function to find the gcd of the given array elements. | 498 | Write a python function to find gcd of two positive integers. |
| 520 | Write a function to find the lcm of the given array elements. | 876 | Write a python function to find lcm of two positive integers. |
| 18 | Write a function to remove characters from the first string which are present in the second string. | 377 | Write a python function to remove all occurrences of a character in a given string. |
| 246 | Write a function for computing square roots. | 518 | Write a function to find the square root of a perfect number. |
| 62 | Write a python function to find smallest number in a list. | 227, 404 | Write a function to find minimum of three numbers. / Write a python function to find the minimum of two numbers. |

### A broader or different task whose solution also covers a very simple eval problem (7)

| Drop from train | Its description | Eval problem | Its description |
|---|---|---|---|
| 65 | Write a function to flatten a list and sum all of its elements. | 798 | Write a python function to find the sum of an array. |
| 294 | Write a function to find the maximum value in a given heterogeneous list. | 517, 672 | Write a python function to find the largest postive number from the given list. / Write a function to find maximum of three numbers. |
| 410 | Write a function to find the minimum value in a given heterogeneous list. | 227, 404 | Write a function to find minimum of three numbers. / Write a python function to find the minimum of two numbers. |
| 446 | Write a python function to count the occurence of all elements of list in a tuple. | 204 | Write a python function to count the occurrence of a given character in a string. |
| 667 | Write a python function to count number of vowels in the string. | 204 | Write a python function to count the occurrence of a given character in a string. |
| 580 | Write a function to remove uneven elements in the nested mixed tuple. | 412, 629 | Write a python function to remove odd numbers from a given list. / Write a python function to find even numbers from a list of numbers. |
| 792 | Write a python function to count the number of lists in a given number of lists. | 813 | Write a function to find length of the string. |

## Other descriptions changed after the notes

Not gap problems. 726 goes back to its original wording (the long one came from the sanitized version). 116 is accepted by JB; 673 gets the same wording. 886 no longer explains how to take an average. 2 and 98 said list although the input is a tuple.

### 116 (eval)

- **Before:** Write a function to convert a given tuple of positive integers into a single integer.
- **Draft:** Write a function to join a tuple of positive integers into a single integer by writing them one after another.
- **Signature:** `def tuple_to_int(nums: tuple[int, ...]) -> int:`
- **First test:** `tuple_to_int((1,2,3))==123`

### 673 (eval)

- **Before:** Write a python function to convert a list of multiple integers into a single integer.
- **Draft:** Write a python function to join a list of positive integers into a single integer by writing them one after another.
- **Signature:** `def convert(list: list[int]) -> int:`
- **First test:** `convert([1,2,3]) == 123`

### 726

- **Before:** Write a function that takes as input a tuple of numbers (t_1,...,t_{N+1}) and returns a tuple of length N where the i-th element of the tuple is equal to t_i * t_{i+1}.
- **Draft:** Write a function to multiply the adjacent elements of the given tuple.
- **Signature:** `def multiply_elements(test_tup: tuple[int, ...]) -> tuple[int, ...]:`
- **First test:** `multiply_elements((1, 5, 7, 8, 10)) == (5, 35, 56, 80)`

### 484

- **Before:** Write a function to remove the matching tuples from the given two tuples.
- **Draft:** Write a function to remove from a list of tuples all those that also occur in another list.
- **Signature:** `def remove_matching_tuple(test_list1: list[tuple[str, str]], test_list2: list[tuple[str, str]]) -> list[tuple[str, str]]:`
- **First test:** `remove_matching_tuple([('Hello', 'dude'), ('How', 'are'), ('you', '?')], [('Hello', 'dude'), ('How', 'are')]) == [('you', '?')]`

### 886 (eval)

- **Before:** Write a function to add all the numbers in a list and divide it with the length of the list.
- **Draft:** Write a function to find the average of the elements in a given tuple.
- **Signature:** `def sum_num(numbers: tuple[int, ...]) -> float:`
- **First test:** `abs(sum_num((8, 2, 3, 0, 7)) - 4.0) < 1e-6`

### 2

- **Before:** Write a function to find the shared elements from the given two lists.
- **Draft:** Write a function to find the shared elements from the given two tuples.
- **Signature:** `def similar_elements(test_tup1: tuple[int, ...], test_tup2: tuple[int, ...]) -> tuple[int, ...]:`
- **First test:** `set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))`

### 98

- **Before:** Write a function to multiply all the numbers in a list and divide with the length of the list.
- **Draft:** Write a function to multiply all the numbers in a tuple and divide with the length of the tuple.
- **Signature:** `def multiply_num(numbers: tuple[int, ...]) -> float:`
- **First test:** `abs(multiply_num((8, 2, 3, -1, 7)) - (-67.2)) < 1e-6`

## Batch 1: the largest gaps (27 problems)

### 327 (eval), solved 1 of 10 without tests, 10 with

- **Before:** Write a function to print check if the triangle is isosceles or not.
- **Draft:** Write a function to check if a triangle with the three given side lengths is isosceles or not.
- **Signature:** `def check_isosceles(x: int, y: int, z: int) -> bool:`
- **First test:** `check_isosceles(6,8,12)==False`
- **Test 2 changes:** `check_isosceles(6,6,12)==True` becomes `check_isosceles(6,6,10)==True`
- **Why more than the text:** Second test: sides 6, 6, 12 do not form a triangle.

### 957 (eval), solved 0 of 10 without tests, 9 with

- **Before:** Write a python function to get the position of rightmost set bit.
- **Draft:** Write a python function to get the position of the rightmost set bit of a number, counting positions from 1.
- **Signature:** `def get_First_Set_Bit_Pos(n: int) -> int:`
- **First test:** `get_First_Set_Bit_Pos(12) == 3`

### 553 (eval), solved 0 of 10 without tests, 5 with

- **Before:** Write a function to convert the given tuple to a floating-point number.
- **Draft:** Write a function to convert a tuple of two integers to a floating-point number, with the first integer before the decimal point and the digits of the second after it.
- **Signature:** `def tuple_to_float(test_tup: tuple[int, ...]) -> float:`
- **First test:** `abs(tuple_to_float((4, 56)) - 4.56) < 1e-6`

### 265, solved 0 of 10 without tests, 10 with

- **Before:** Write a function that takes in a list and an integer n and splits a list for every nth element, returning a list of the resulting lists.
- **Draft:** Write a function to split a list into `step` lists, where the i-th list holds every `step`-th element starting from the i-th.
- **Signature:** `def list_split(S: list[str | int], step: int) -> list[list[str | int]]:`
- **First test:** `list_split(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n'],3)==[['a', 'd', 'g', 'j', 'm'], ['b', 'e', 'h', 'k', 'n'], ['c', 'f', 'i', 'l']]`

### 307, solved 0 of 10 without tests, 10 with

- **Before:** Write a function to get a colon of a tuple.
- **Draft:** Write a function to append the value n to the list at index m of a tuple and return the resulting tuple.
- **Signature:** `def colon_tuplex(tuplex: tuple[str, int, list, bool], m: int, n: int) -> tuple[str, int, list[int], bool]:`
- **First test:** `colon_tuplex(("HELLO", 5, [], True) ,2,50)==("HELLO", 5, [50], True)`

### 376, solved 0 of 10 without tests, 10 with

- **Before:** Write a function to remove tuple elements that occur more than once and replace the duplicates with some custom value.
- **Draft:** Write a function to replace every repeated occurrence of an element in a tuple with 'MSP', keeping its first occurrence.
- **Signature:** `def remove_replica(test_tup: tuple[int, ...]) -> tuple:`
- **First test:** `remove_replica((1, 1, 4, 4, 4, 5, 5, 6, 7, 7)) == (1, 'MSP', 4, 'MSP', 'MSP', 5, 'MSP', 6, 7, 'MSP')`

### 475, solved 0 of 10 without tests, 10 with

- **Before:** Write a function to sort a dictionary by value.
- **Draft:** Write a function to sort a dictionary by value in descending order.
- **Signature:** `def sort_counter(dict1: dict[str, int]) -> list[tuple[str, int]]:`
- **First test:** `sort_counter({'Math':81, 'Physics':83, 'Chemistry':87})==[('Chemistry', 87), ('Physics', 83), ('Math', 81)]`

### 857, solved 0 of 10 without tests, 10 with

- **Before:** Write a function to list out the list of given strings individually.
- **Draft:** Write a function to convert each string in a given list into a list of its characters.
- **Signature:** `def listify_list(list1: list[str]) -> list[list[str]]:`
- **First test:** `listify_list(['Red', 'Blue', 'Black', 'White', 'Pink'])==[['R', 'e', 'd'], ['B', 'l', 'u', 'e'], ['B', 'l', 'a', 'c', 'k'], ['W', 'h', 'i', 't', 'e'], ['P', 'i', 'n', 'k']]`

### 865, solved 0 of 10 without tests, 10 with

- **Before:** Write a function to print n-times a list.
- **Draft:** Write a function to multiply every element of a list by n.
- **Signature:** `def ntimes_list(nums: list[int], n: int) -> list[int]:`
- **First test:** `ntimes_list([1, 2, 3, 4, 5, 6, 7],3)==[3, 6, 9, 12, 15, 18, 21]`

### 81, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to zip the two given tuples.
- **Draft:** Write a function to zip two tuples, repeating the second one from its start whenever it runs out.
- **Signature:** `def zip_tuples(test_tup1: tuple[int, ...], test_tup2: tuple[int, ...]) -> list[tuple[int, int]]:`
- **First test:** `zip_tuples((7, 8, 4, 5, 9, 10),(1, 5, 6) ) == [(7, 1), (8, 5), (4, 6), (5, 1), (9, 5), (10, 6)]`

### 102, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to convert a snake case string to camel case string.
- **Draft:** Write a function to convert a snake case string to camel case with the first letter also capitalized.
- **Signature:** `def snake_to_camel(word: str) -> str:`
- **First test:** `snake_to_camel('python_program')=='PythonProgram'`

### 132, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to convert a tuple to a string.
- **Draft:** Write a function to concatenate the strings in a tuple into one string.
- **Signature:** `def tup_string(tup1: tuple[str, ...]) -> str:`
- **First test:** `tup_string(('e', 'x', 'e', 'r', 'c', 'i', 's', 'e', 's'))==("exercises")`

### 299, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to calculate the maximum aggregate from the list of tuples.
- **Draft:** Write a function to find the name with the highest total score in a list of (name, score) tuples, returned together with that total.
- **Signature:** `def max_aggregate(stdata: list[tuple[str, int]]) -> tuple[str, int]:`
- **First test:** `max_aggregate([('Juan Whelan',90),('Sabah Colley',88),('Peter Nichols',7),('Juan Whelan',122),('Sabah Colley',84)])==('Juan Whelan', 212)`

### 305, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to return two words from a list of words starting with letter 'p'.
- **Draft:** Write a function to find the first string in a list in which both words start with 'P', and return its two words. Every string consists of two words separated by a space.
- **Signature:** `def start_withp(words: list[str]) -> tuple[str, str]:`
- **First test:** `start_withp(["Python PHP", "Java JavaScript", "c c++"])==('Python', 'PHP')`
- **Test 3 (hidden) changes:** `start_withp(["Pqrst Pqr","qrstuv"])==('Pqrst','Pqr')` becomes `start_withp(["qrstuv wx","Pqrst Pqr"])==('Pqrst','Pqr')`
- **Why more than the text:** Hidden test: in all three tests the first string was the answer, so splitting the first string passed.

### 324, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to extract the sum of alternate chains of tuples.
- **Draft:** Write a function to find the sum of the elements at odd indices and the sum of the elements at even indices of a tuple, returned in this order.
- **Signature:** `def sum_of_alternates(test_tuple: tuple[int, ...]) -> tuple[int, int]:`
- **First test:** `sum_of_alternates((5, 6, 3, 6, 10, 34)) == (46, 18)`

### 326, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to get the word with most number of occurrences in the given strings list.
- **Draft:** Write a function to find the word that occurs most often across all the strings in a given list.
- **Signature:** `def most_occurrences(test_list: list[str]) -> str:`
- **First test:** `most_occurrences(["UTS is best for RTF", "RTF love UTS", "UTS is best"] ) == 'UTS'`
- **Test 3 (hidden) changes:** `most_occurrences(["Families can be reunited", "people can be reunited", "Tasks can be achieved "] ) == 'can'` becomes `most_occurrences(["Families can be reunited", "people can be reunited", "Tasks can wait"] ) == 'can'`
- **Why more than the text:** Hidden test: 'can' and 'be' were tied.

### 370, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to sort a tuple by its float element.
- **Draft:** Write a function to sort a list of (item, price) tuples by the numerical value of the price, from highest to lowest.
- **Signature:** `def float_sort(price: list[tuple[str, str]]) -> list[tuple[str, str]]:`
- **First test:** `float_sort([('item1', '12.20'), ('item2', '15.10'), ('item3', '24.5')])==[('item3', '24.5'), ('item2', '15.10'), ('item1', '12.20')]`

### 630, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to extract all the adjacent coordinates of the given coordinate tuple.
- **Draft:** Write a function to find all points whose coordinates each differ by at most 1 from those of the given point, including the point itself, in increasing order.
- **Signature:** `def get_coordinates(test_tup: tuple[int, ...]) -> list[list[int]]:`
- **First test:** `get_coordinates((3, 4)) == [[2, 3], [2, 4], [2, 5], [3, 3], [3, 4], [3, 5], [4, 3], [4, 4], [4, 5]]`

### 660, solved 0 of 10 without tests, 9 with

- **Before:** Write a python function to choose points from two ranges such that no point lies in both the ranges.
- **Draft:** Given the ranges of integers from l1 to r1 and from l2 to r2, both ends included, write a python function to find the smallest and the largest integer that lie in exactly one of the two ranges.
- **Signature:** `def find_Points(l1: int, r1: int, l2: int, r2: int) -> tuple[int, int]:`
- **First test:** `find_Points(5,10,1,5) == (1,10)`
- **Why more than the text:** Reference: it returned -1 when the two ranges start or end at the same number.

### 679, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to access dictionary key’s element by index.
- **Draft:** Write a function to find the key at a given index of a dictionary, in insertion order.
- **Signature:** `def access_key(ditionary: dict[str, int], key: int) -> str:`
- **First test:** `access_key({'physics': 80, 'math': 90, 'chemistry': 86},0)== 'physics'`

### 812, solved 0 of 10 without tests, 9 with

- **Before:** Write a function to abbreviate 'road' as 'rd.' in a given string.
- **Draft:** Write a function to abbreviate 'Road' at the end of a street name as 'Rd.'.
- **Signature:** `def road_rd(street: str) -> str:`
- **First test:** `road_rd("ravipadu Road")==('ravipadu Rd.')`

### 215, solved 0 of 10 without tests, 8 with

- **Before:** Write a function to decode a run-length encoded given list.
- **Draft:** Write a function to decode a run-length encoded list, in which an element that occurs n > 1 times in a row is stored as [n, element] and any other element as itself.
- **Signature:** `def decode_list(alist: list) -> list[int | str]:`
- **First test:** `decode_list([[2, 1], 2, 3, [2, 4], 5,1])==[1,1,2,3,4,4,5,1]`

### 259, solved 0 of 10 without tests, 8 with

- **Before:** Write a function to maximize the given two tuples.
- **Draft:** Write a function to take the element-wise maximum of two tuples of pairs.
- **Signature:** `def maximize_elements(test_tup1: tuple[tuple[int, int], ...], test_tup2: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:`
- **First test:** `maximize_elements(((1, 3), (4, 5), (2, 9), (1, 10)), ((6, 7), (3, 9), (1, 1), (7, 3))) == ((6, 7), (4, 9), (2, 9), (7, 10))`

### 380, solved 0 of 10 without tests, 8 with

- **Before:** Write a function to generate a two-dimensional array.
- **Draft:** Write a function to generate a two-dimensional array with the given numbers of rows and columns, in which each element is the product of its row index and its column index.
- **Signature:** `def multi_list(rownum: int, colnum: int) -> list[list[int]]:`
- **First test:** `multi_list(3,4)==[[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 4, 6]]`

### 951, solved 0 of 10 without tests, 7 with

- **Before:** Write a function to find the maximum of similar indices in two lists of tuples.
- **Draft:** Write a function to take the element-wise maximum of two lists of pairs.
- **Signature:** `def max_similar_indices(test_list1: list[tuple[int, int]], test_list2: list[tuple[int, int]]) -> list[tuple[int, int]]:`
- **First test:** `max_similar_indices([(2, 4), (9, 7), (5, 1)],[(5, 4), (8, 10), (8, 14)]) == [(5, 4), (9, 10), (8, 14)]`
- **Test 1 changes:** `max_similar_indices([(2, 4), (6, 7), (5, 1)],[(5, 4), (8, 10), (8, 14)]) == [(5, 4), (8, 10), (8, 14)]` becomes `max_similar_indices([(2, 4), (9, 7), (5, 1)],[(5, 4), (8, 10), (8, 14)]) == [(5, 4), (9, 10), (8, 14)]`
- **Test 2 changes:** `max_similar_indices([(3, 5), (7, 8), (6, 2)],[(6, 5), (9, 11), (9, 15)]) == [(6, 5), (9, 11), (9, 15)]` becomes `max_similar_indices([(3, 5), (7, 12), (6, 2)],[(6, 5), (9, 11), (9, 15)]) == [(6, 5), (9, 12), (9, 15)]`
- **Test 3 (hidden) changes:** `max_similar_indices([(4, 6), (8, 9), (7, 3)],[(7, 6), (10, 12), (10, 16)]) == [(7, 6), (10, 12), (10, 16)]` becomes `max_similar_indices([(4, 6), (8, 9), (11, 3)],[(7, 6), (10, 12), (10, 16)]) == [(7, 6), (10, 12), (11, 16)]`
- **Why more than the text:** Tests: in all three the answer was simply the second list, so returning it passed.

### 413, solved 4 of 10 without tests, 10 with

- **Before:** Write a function to extract the nth element from a given list of tuples.
- **Draft:** Write a function to extract the element at index n from each tuple in a given list.
- **Signature:** `def extract_nth_element(list1: list[tuple[str, int, int]], n: int) -> list[str | int]:`
- **First test:** `extract_nth_element([('Greyson Fulton', 98, 99), ('Brady Kent', 97, 96), ('Wyatt Knott', 91, 94), ('Beau Turnbull', 94, 98)] ,0)==['Greyson Fulton', 'Brady Kent', 'Wyatt Knott', 'B...`

### 503, solved 3 of 10 without tests, 9 with

- **Before:** Write a function to add consecutive numbers of a given list.
- **Draft:** Write a function to find the sum of each pair of neighboring numbers in a list.
- **Signature:** `def add_consecutive_nums(nums: list[int]) -> list[int]:`
- **First test:** `add_consecutive_nums([1, 1, 3, 4, 4, 5, 6, 7])==[2, 4, 7, 8, 9, 11, 13]`

## Batch 2 (23 problems)

### 437, solved 0 of 10 without tests, 8 with

- **Before:** Write a function to remove odd characters in a string.
- **Draft:** Write a function to remove the characters at odd positions of a string, counting positions from 1.
- **Signature:** `def remove_odd(str1: str) -> str:`
- **First test:** `remove_odd("python")==("yhn")`

### 536, solved 0 of 10 without tests, 8 with

- **Before:** Write a function to select the nth items of a list.
- **Draft:** Write a function to select every nth item of a list, starting with the first item.
- **Signature:** `def nth_items(list: list[int], n: int) -> list[int]:`
- **First test:** `nth_items([1, 2, 3, 4, 5, 6, 7, 8, 9],2)==[1, 3, 5, 7, 9]`

### 544, solved 2 of 10 without tests, 10 with

- **Before:** Write a function to flatten the tuple list to a string.
- **Draft:** Write a function to join all the strings in a list of tuples into one string, separated by spaces.
- **Signature:** `def flatten_tuple(test_list: list[tuple[str, ...]]) -> str:`
- **First test:** `flatten_tuple([('1', '4', '6'), ('5', '8'), ('2', '9'), ('1', '10')]) == '1 4 6 5 8 2 9 1 10'`

### 627, solved 0 of 10 without tests, 8 with

- **Before:** Write a python function to find the smallest missing non-negative integer from a sorted list of non-negative integers.
- **Draft:** Write a python function to find the smallest non-negative integer missing from a sorted list.
- **Signature:** `def find_First_Missing(array: list[int]) -> int:`
- **First test:** `find_First_Missing([0,1,2,3]) == 4`
- **Why more than the text:** Reference: the old one relied on every number being distinct and non-negative, which the description no longer says.

### 650, solved 0 of 10 without tests, 8 with

- **Before:** Write a python function to check whether the given two arrays are equal or not.
- **Draft:** Write a python function to check whether two arrays contain the same elements the same number of times, in any order.
- **Signature:** `def are_Equal(arr1: list[int], arr2: list[int]) -> bool:`
- **First test:** `are_Equal([1,2,3], [3,2,1]) == True`
- **Test 3 (hidden) changes:** `are_Equal([8,9], [4,5,6]) == False` becomes `are_Equal([1,2,2], [1,1,2]) == False`
- **Why more than the text:** Reference: it never compared the largest elements, so [1, 2] and [1, 3] were equal. Hidden test: ignoring the counts passed.

### 652, solved 0 of 10 without tests, 8 with

- **Before:** Write a function to flatten the given tuple matrix into the tuple list with each tuple representing each column.
- **Draft:** Given a list of lists of pairs, write a function to return two tuples in a list: the first numbers of all the pairs, and the second numbers of all the pairs.
- **Signature:** `def matrix_to_list(test_list: list[list[tuple[int, int]]]) -> list[tuple[int, ...]]:`
- **First test:** `matrix_to_list([[(4, 5), (7, 8)], [(10, 13), (18, 17)], [(0, 4), (10, 1)]]) == [(4, 7, 10, 18, 0, 10), (5, 8, 13, 17, 4, 1)]`

### 939, solved 1 of 10 without tests, 9 with

- **Before:** Write a function to sort a list of dictionaries.
- **Draft:** Write a function to sort a list of dictionaries by their 'color' value.
- **Signature:** `def sorted_models(models: list[dict[str, str | int]]) -> list[dict[str, str | int]]:`
- **First test:** `sorted_models([{'make':'Nokia', 'model':216, 'color':'Black'}, {'make':'Mi Max', 'model':2, 'color':'Gold'}, {'make':'Samsung', 'model': 7, 'color':'Blue'}])==[{'make': 'Nokia', 'm...`

### 206, solved 1 of 10 without tests, 8 with

- **Before:** Write a function to perform the adjacent element concatenation in the given tuples.
- **Draft:** Write a function to concatenate each pair of neighboring strings in a tuple.
- **Signature:** `def concatenate_elements(test_tup: tuple[str, ...]) -> tuple[str, ...]:`
- **First test:** `concatenate_elements(("DSP ", "IS ", "BEST ", "FOR ", "ALL ", "UTS")) == ('DSP IS ', 'IS BEST ', 'BEST FOR ', 'FOR ALL ', 'ALL UTS')`

### 289, solved 0 of 10 without tests, 7 with

- **Before:** Write a python function to calculate the number of odd days in a given year.
- **Draft:** Write a python function to calculate the number of odd days in the years 1 to N of the Gregorian calendar.
- **Signature:** `def odd_Days(N: int) -> int:`
- **First test:** `odd_Days(100) == 5`

### 341, solved 2 of 10 without tests, 9 with

- **Before:** Write a function to convert the given set into ordered tuples.
- **Draft:** Write a function to convert a set into a tuple sorted in increasing order.
- **Signature:** `def set_to_tuple(s: set[int]) -> tuple[int, ...]:`
- **First test:** `set_to_tuple({1, 2, 3, 4, 5}) == (1, 2, 3, 4, 5)`

### 361, solved 3 of 10 without tests, 10 with

- **Before:** Write a function to remove empty lists from a given list of lists.
- **Draft:** Write a function to remove the empty lists from a given list and keep all its other elements.
- **Signature:** `def remove_empty(list1: list[list[int] | str]) -> list[str | list[int]]:`
- **First test:** `remove_empty([[], [], [], 'Red', 'Green', [1,2], 'Blue', [], []])==['Red', 'Green', [1, 2], 'Blue']`
- **Why more than the text:** Reference: it also removed empty strings.

### 431, solved 2 of 10 without tests, 9 with

- **Before:** Write a function that takes two lists and returns true if they have at least one common element.
- **Draft:** no change to the text
- **Signature:** `def common_element(list1: list[int | str], list2: list[int | str]) -> bool:`
- **First test:** `common_element([1,2,3,4,5], [5,6,7,8,9])==True`
- **Test 2 changes:** `common_element([1,2,3,4,5], [6,7,8,9])==None` becomes `common_element([1,2,3,4,5], [6,7,8,9])==False`
- **Why more than the text:** Second test and reference: False instead of None (rule 8). The description already says this.

### 572, solved 0 of 10 without tests, 7 with

- **Before:** Write a python function to remove duplicate numbers from a given number of lists.
- **Draft:** Write a python function to keep only the numbers that occur exactly once in a given list.
- **Signature:** `def two_unique_nums(nums: list[int]) -> list[int]:`
- **First test:** `two_unique_nums([1,2,3,2,3,4,5]) == [1, 4, 5]`

### 610, solved 0 of 10 without tests, 7 with

- **Before:** Write a python function which takes a list and returns a list with the same elements, but the k'th element removed.
- **Draft:** Write a python function to remove the k'th element from a list, counting from 1.
- **Signature:** `def remove_kth_element(list1: list[int], L: int) -> list[int]:`
- **First test:** `remove_kth_element([1,1,2,3,4,4,5,1],3)==[1, 1, 3, 4, 4, 5, 1]`

### 694, solved 1 of 10 without tests, 8 with

- **Before:** Write a function to extract unique values from the given dictionary values.
- **Draft:** Write a function to find the distinct values in all the lists of a dictionary, in increasing order.
- **Signature:** `def extract_unique(test_dict: dict[str, list[int]]) -> list[int]:`
- **First test:** `extract_unique({'msm' : [5, 6, 7, 8],'is' : [10, 11, 7, 5],'best' : [6, 12, 10, 8],'for' : [1, 2, 5]} ) == [1, 2, 5, 6, 7, 8, 10, 11, 12]`

### 783, solved 0 of 10 without tests, 7 with

- **Before:** Write a function to convert rgb color to hsv color.
- **Draft:** Write a function to convert an RGB color to HSV, with the hue in degrees and the saturation and value in percent.
- **Signature:** `def rgb_to_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:`
- **First test:** `[round(x, 4) for x in rgb_to_hsv(255, 255, 255)] == [0, 0.0, 100.0]`

### 810, solved 0 of 10 without tests, 7 with

- **Before:** Write a function to iterate over elements repeating each as many times as its count.
- **Draft:** Write a function to build a list with 'p' repeated a times, then 'q' repeated b times, 'r' repeated c times and 's' repeated d times. A negative count means no repetitions.
- **Signature:** `def count_variable(a: int, b: int, c: int, d: int) -> list[str]:`
- **First test:** `count_variable(4,2,0,-2)==['p', 'p', 'p', 'p', 'q', 'q']`

### 944, solved 0 of 10 without tests, 7 with

- **Before:** Write a function to separate and print the numbers and their position of a given string.
- **Draft:** Write a function to find the index at which the first number in a given string starts.
- **Signature:** `def num_position(text: str) -> int:`
- **First test:** `num_position("there are 70 flats in this apartment")==10`

### 73, solved 0 of 10 without tests, 6 with

- **Before:** Write a function to split the given string with multiple delimiters.
- **Draft:** Write a function to split a string at every newline and every '*'.
- **Signature:** `def multiple_split(text: str) -> list[str]:`
- **First test:** `multiple_split('Forces of the \ndarkness*are coming into the play.') == ['Forces of the ', 'darkness', 'are coming into the play.']`
- **Why more than the text:** Reference: it also split at ', ' and '; ', which no test shows.

### 188, solved 0 of 10 without tests, 6 with

- **Before:** Write a python function to check whether the given number can be represented by product of two squares or not.
- **Draft:** Write a python function to check whether a number is the product of two square numbers that are both greater than 1.
- **Signature:** `def prod_Square(n: int) -> bool:`
- **First test:** `prod_Square(25) == False`

### 317, solved 0 of 10 without tests, 6 with

- **Before:** Write a function to reflect the modified run-length encoding from a list.
- **Draft:** Write a function to run-length encode a list or string: an element that occurs n > 1 times in a row becomes [n, element], and any other element stays as it is.
- **Signature:** `def modified_encode(alist: list[int] | str) -> list:`
- **First test:** `modified_encode([1,1,2,3,4,4,5,1])==[[2, 1], 2, 3, [2, 4], 5, 1]`

### 390, solved 3 of 10 without tests, 9 with

- **Before:** Write a function to apply a given format string to all of the elements in a list.
- **Draft:** Write a function to insert each element of a list into a given format string such as 'temp{0}', and return the resulting strings.
- **Signature:** `def add_string(list_: list[int | str], string: str) -> list[str]:`
- **First test:** `add_string([1,2,3,4],'temp{0}')==['temp1', 'temp2', 'temp3', 'temp4']`

### 464, solved 4 of 10 without tests, 10 with

- **Before:** Write a function to check if all values are same in a dictionary.
- **Draft:** Write a function to check if all the values in a dictionary are equal to n.
- **Signature:** `def check_value(dict: dict[str, int], n: int) -> bool:`
- **First test:** `check_value({'Cierra Vega': 12, 'Alden Cantrell': 12, 'Kierra Gentry': 12, 'Pierre Cox': 12},10)==False`

## Batch 3 (19 problems)

### 626, solved 3 of 10 without tests, 9 with

- **Before:** Write a python function to find the area of the largest triangle that can be inscribed in a semicircle with a given radius.
- **Draft:** Write a python function to find the area of the largest triangle that can be inscribed in a semicircle with a given radius. Return None if the radius is negative.
- **Signature:** `def triangle_area(r: int) -> int | None:`
- **First test:** `triangle_area(-1) == None`

### 722, solved 1 of 10 without tests, 7 with

- **Before:** The input is given as - a dictionary with a student name as a key and a tuple of float (student_height, student_weight) as a value, - minimal height, - minimal weight. Write a function to filter students that have height and weight above the minimum.
- **Draft:** Given a dictionary that maps student names to (height, weight) tuples, write a function to keep only the students whose height is at least h and whose weight is at least w.
- **Signature:** `def filter_data(students: dict[str, tuple[float, int]], h: float, w: int) -> dict[str, tuple[float, int]]:`
- **First test:** `filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},6.0,70)=={'Cierra Vega': (6.2, 70)}`

### 881, solved 1 of 10 without tests, 7 with

- **Before:** Write a function to find the sum of first even and odd number of a given list.
- **Draft:** Write a function to find the sum of the first even number and the first odd number in a given list.
- **Signature:** `def sum_even_odd(list1: list[int]) -> int:`
- **First test:** `sum_even_odd([1,3,5,7,4,1,6,8])==5`

### 26, solved 0 of 10 without tests, 5 with

- **Before:** Write a function to check if the given tuple list has all k elements.
- **Draft:** Write a function to check if every element of every tuple in a list is equal to K.
- **Signature:** `def check_k_elements(test_list: list[tuple[int, ...]], K: int) -> bool:`
- **First test:** `check_k_elements([(4, 4), (4, 4, 4), (4, 4), (4, 4, 4, 4), (4, )], 4) == True`

### 42, solved 4 of 10 without tests, 9 with

- **Before:** Write a python function to find the sum of repeated elements in a given array.
- **Draft:** Write a python function to find the sum of all the elements that occur more than once in a given array, counting every occurrence.
- **Signature:** `def find_Sum(arr: list[int]) -> int:`
- **First test:** `find_Sum([1,2,3,1,1,4,5,6]) == 3`

### 107, solved 0 of 10 without tests, 5 with

- **Before:** Write a python function to count hexadecimal numbers for a given range.
- **Draft:** Write a python function to count how many times the digits A to F occur when the integers from L to R, both included, are written in hexadecimal.
- **Signature:** `def count_Hexadecimal(L: int, R: int) -> int:`
- **First test:** `count_Hexadecimal(10,15) == 6`

### 150, solved 0 of 10 without tests, 5 with

- **Before:** Write a python function to find whether the given number is present in the infinite sequence or not.
- **Draft:** Write a python function to check whether b occurs in the infinite arithmetic sequence that starts at a and has common difference c.
- **Signature:** `def does_Contain_B(a: int, b: int, c: int) -> bool:`
- **First test:** `does_Contain_B(1,7,3) == True`

### 190, solved 0 of 10 without tests, 5 with

- **Before:** Write a python function to count the number of integral co-ordinates that lie inside a square.
- **Draft:** Write a python function to count the points with integer coordinates that lie strictly inside the square with lower left corner (x1, y1) and upper right corner (x2, y2).
- **Signature:** `def count_Intgral_Points(x1: int, y1: int, x2: int, y2: int) -> int:`
- **First test:** `count_Intgral_Points(1,1,4,4) == 4`
- **Test 2 changes:** `count_Intgral_Points(1,2,1,2) == 1` becomes `count_Intgral_Points(1,2,6,7) == 16`
- **Why more than the text:** Second test: the square was a single point and the expected answer 1 was wrong.

### 318, solved 1 of 10 without tests, 6 with

- **Before:** Write a python function to find the maximum volume of a cuboid with given sum of sides.
- **Draft:** Write a python function to find the maximum volume of a cuboid whose length, width and height are non-negative integers with sum s.
- **Signature:** `def max_volume(s: int) -> int:`
- **First test:** `max_volume(8) == 18`

### 323, solved 0 of 10 without tests, 5 with

- **Before:** Write a function to re-arrange the given array in alternating positive and negative items.
- **Draft:** Write a function to rearrange an array so that negative and non-negative numbers alternate, starting with a negative number. Keep the order within each group, and put the numbers left over at the end.
- **Signature:** `def re_arrange(arr: list[int]) -> list[int]:`
- **First test:** `re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8]) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]`

### 343, solved 0 of 10 without tests, 5 with

- **Before:** Write a function to calculate the number of digits and letters in a string.
- **Draft:** Write a function to count the letters and the digits in a string, returned in this order.
- **Signature:** `def dig_let(s: str) -> tuple[int, int]:`
- **First test:** `dig_let("python")==(6,0)`

### 440, solved 0 of 10 without tests, 5 with

- **Before:** Write a function to find the first adverb and their positions in a given sentence.
- **Draft:** Write a function to find the first word ending in 'ly' in a given sentence. Return its start index, the index just after its end, and the word.
- **Signature:** `def find_adverb_position(text: str) -> tuple[int, int, str]:`
- **First test:** `find_adverb_position("clearly!! we can see the sky")==(0, 7, 'clearly')`
- **Why more than the text:** Reference: it also found 'ly' inside a word such as 'polygon'.

### 500, solved 0 of 10 without tests, 5 with

- **Before:** Write a function to concatenate all elements of the given list into a string.
- **Draft:** Write a function to join the strings in a given list into one string, separated by spaces.
- **Signature:** `def concatenate_elements(list: list[str]) -> str:`
- **First test:** `concatenate_elements(['hello','there','have','a','rocky','day'] ) == 'hello there have a rocky day'`
- **Test 1 changes:** `concatenate_elements(['hello','there','have','a','rocky','day'] ) == '  hello there have a rocky day'` becomes `concatenate_elements(['hello','there','have','a','rocky','day'] ) == 'hello there have a rocky day'`
- **Test 2 changes:** `concatenate_elements([ 'Hi', 'there', 'How','are', 'you'] ) == '  Hi there How are you'` becomes `concatenate_elements([ 'Hi', 'there', 'How','are', 'you'] ) == 'Hi there How are you'`
- **Test 3 (hidden) changes:** `concatenate_elements([ 'Part', 'of', 'the','journey', 'is', 'end'] ) == '  Part of the journey is end'` becomes `concatenate_elements([ 'Part', 'of', 'the','journey', 'is', 'end'] ) == 'Part of the journey is end'`
- **Why more than the text:** Tests and reference: the answer started with two spaces.

### 581, solved 0 of 10 without tests, 5 with

- **Before:** Write a python function to find the surface area of a square pyramid with a given base edge and slant height.
- **Draft:** no change to the text (corrected from "height" to "slant height" after the Qwen run)
- **Signature:** `def surface_Area(b: int, s: int) -> int:`
- **First test:** `surface_Area(3,4) == 33`

### 642, solved 0 of 10 without tests, 5 with

- **Before:** Write a function to remove similar rows from the given tuple matrix.
- **Draft:** Given a list of rows that each hold pairs of numbers, write a function to find the distinct rows, where rows with the same pairs in a different order count as equal. Return a set with each row as a tuple of its pairs in increasing order.
- **Signature:** `def remove_similar_row(test_list: list[list[tuple[int, int]]]) -> set[tuple[tuple[int, int], tuple[int, int]]]:`
- **First test:** `remove_similar_row([[(4, 5), (3, 2)], [(2, 2), (4, 6)], [(3, 2), (4, 5)]] ) == {((2, 2), (4, 6)), ((3, 2), (4, 5))}`
- **Why more than the text:** Reference: it also removed repeated pairs within a row.

### 767, solved 2 of 10 without tests, 7 with

- **Before:** Write a python function to count the number of pairs in a list of numbers whose sum is equal to 'sum'.
- **Draft:** Write a python function to count the pairs of numbers in a list whose sum is equal to 'sum'. Equal numbers at different positions count as different numbers.
- **Signature:** `def get_pairs_count(arr: list[int], sum: int) -> int:`
- **First test:** `get_pairs_count([1,1,1,1],2) == 6`

### 780, solved 4 of 10 without tests, 9 with

- **Before:** Write a function to find the combinations of sums with tuples in the given tuple list.
- **Draft:** Write a function to add every two tuples in a list element by element, returned in the order first with second, first with third, and so on.
- **Signature:** `def find_combinations(test_list: list[tuple[int, int]]) -> list[tuple[int, int]]:`
- **First test:** `find_combinations([(2, 4), (6, 7), (5, 1), (6, 10)]) == [(8, 11), (7, 5), (8, 14), (11, 8), (12, 17), (11, 11)]`

### 791, solved 5 of 10 without tests, 10 with

- **Before:** Write a function to remove tuples from the given tuple.
- **Draft:** Write a function to remove every element that is itself a tuple from the given tuple.
- **Signature:** `def remove_nested(test_tup: tuple) -> tuple[int, ...]:`
- **First test:** `remove_nested((1, 5, 7, (4, 6), 10)) == (1, 5, 7, 10)`

### 867, solved 0 of 10 without tests, 5 with

- **Before:** Write a python function to add a minimum number such that the sum of array becomes even.
- **Draft:** Write a python function to find the smallest positive integer that has to be added to the sum of an array to make it even.
- **Signature:** `def min_Num(arr: list[int]) -> int:`
- **First test:** `min_Num([1,2,3,4,5,6,7,8,9]) == 1`
