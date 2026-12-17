# Draft of dataset v2: drops and remaining gaps

Generated 2026-12-16 from `audit/v2_decisions.json` and jobs 577240, 577241 (UofT). The numbers and their reading are in `LOG.md`.

## Drops (approved by JB, 2026-12-17)

Ids are MBPP numbers. If a copy is in eval, the eval copy stays.

| Dropped | Set | Reason | Its description | Description of the copy that stays |
|---|---|---|---|---|
| 40 | train | same task as 97 | Write a function to find frequency of the elements in a given list of lists using collections module. | Write a function to find frequency of each element in a flattened list of lists, returned in a dictionary. |
| 41 | train | same task as 629 | Write a function to filter even numbers using lambda function. | Write a python function to find even numbers from a list of numbers. |
| 43 | train | same task as 16 | Write a function to find sequences of lowercase letters joined with an underscore using regex. | Write a function that checks whether a string consists of two sequences of lowercase letters joined with an underscore. |
| 46 | eval | same task as 281 | Write a python function to determine whether all the numbers are different from each other are not. | Write a python function to check if the elements of a given list are unique or not. |
| 49 | train | same task as 551 | Write a function to extract every first or specified element from a given two-dimensional list. | Write a function to extract a specified column, counted from 0, from a given nested list. |
| 53 | train | same task as 396 | Write a python function to check whether the first and last characters of a given string are equal or not. | Write a function to check whether the given string starts and ends with the same character or not. |
| 67 | train | same task as 608 | Write a function to find the number of ways to partition a set of bell numbers. | Write a python function to find nth bell number. |
| 104 | train | same task as 569 | Write a function to sort each sublist of strings in a given list of lists using lambda function. | Write a function to sort each sublist of strings in a given list of lists. |
| 154 | train | same task as 551 | Write a function to extract every specified element from a given two dimensional list. | Write a function to extract a specified column, counted from 0, from a given nested list. |
| 186 | train | same task as 178 | Write a function to search some literals strings in a string by using regex. | Write a function to check whether any of the given strings occurs in a text. |
| 217 | train | same task as 602 | Write a python function to find the first repeated character in a given string. | Write a python function to find the first repeated character in a given string. |
| 232 | train | same task as 4 | Write a function to get the n largest items from a dataset. | Write a function to find the n largest integers from a given list of numbers, returned in descending order. |
| 242 | train | same task as 813 | Write a function to count total characters in a string. | Write a function to find length of the string. |
| 302 | eval | same task as 199 | Write a python function to find the most significant bit number which is also a set bit. | Write a python function to find highest power of 2 less than or equal to given number. |
| 316 | train | same task as 793 | Write a function to find the index of the last occurrence of a given number in a sorted array. | Write a python function to find the last position of an element in a sorted array. |
| 338 | train | same task as 30 | Write a python function to count the number of substrings with same first and last characters. | Write a python function to count all the substrings starting and ending with same characters. |
| 402 | eval | same task as 952 | Write a function to compute the value of ncr%p. | Write a function to compute the value of ncr mod p. |
| 411 | train | same task as 102 | Write a function to convert the given snake case string to camel case string by using regex. | Write a function to convert a snake case string to camel case string. |
| 426 | train | same task as 554 | Write a function to filter odd numbers using lambda function. | Write a python function which takes a list of integers and only returns the odd ones. |
| 439 | train | same task as 673 | Write a function to convert a list of multiple integers into a single integer. | Write a python function to convert a list of multiple integers into a single integer. |
| 451 | train | same task as 678 | Write a function to remove all whitespaces from the given string using regex. | Write a python function to remove spaces from a given string. |
| 480 | train | same task as 937 | Write a python function to find the maximum occurring character in a given string. | Write a function to find the most common character in a given string. |
| 495 | train | same task as 478 | Write a function to remove lowercase substrings from a given string by using regex. | Write a function to remove lowercase substrings from a given string. |
| 496 | train | same task as 10 | Write a function to find the smallest integers from a given list of numbers using heap queue algorithm. | Write a function to get the n smallest items from a dataset. |
| 523 | train | expects three exact sentences; too contrived (rule 7) | Write a function to check whether a given string has a capital letter, a lower case letter, a number and specified length using lambda function. |  |
| 527 | train | same task as 767 | Write a function to find all pairs in an integer array whose sum is equal to a given number. | Write a python function to count the number of pairs in a list of numbers whose sum is equal to 'sum'. |
| 528 | train | same task as 50 | Write a function to find the list of lists with minimum length. | Write a function to find the list with minimum length. |
| 538 | train | same task as 310 | Write a python function to convert a given string list to a tuple. | Write a function to convert a given string to a tuple of characters. |
| 542 | train | same task as 732 | Write a function to replace all occurrences of spaces, commas, or dots with a colon in the given string by using regex. | Write a function to replace all occurrences of spaces, commas, or dots with a colon. |
| 563 | train | same task as 725 | Write a function to extract values between quotation marks of a string. | Write a function to extract values between quotation marks " " of the given string. |
| 573 | train | same task as 25 | Write a python function to calculate the product of the unique numbers of a given list. | Write a python function to find the product of non-repeated elements in a given array. |
| 596 | train | the size in bytes of a tuple depends on the Python version, and the tests need an import | Write a function to find the size of the given tuple. |  |
| 632 | train | same task as 505 | Write a python function to move all zeroes to the end of the given list. | Write a function to move all zeroes to the end of the given array. |
| 649 | train | same task as 170 | Write a python function to calculate the sum of the numbers in a list between the indices of a specified range. | Write a function to find the sum of numbers in a list within a range specified by two indices. |
| 653 | train | same task as 174 | Write a function to group a sequence of key-value pairs into a dictionary of lists using collections module. | Write a function to group a sequence of key-value pairs into a dictionary of lists. |
| 658 | train | same task as 130 | Write a function to find the item with maximum occurrences in a given list. | Write a function to find the item with maximum frequency in a given list. |
| 666 | eval | same task as 204 | Write a function to count occurrence of a character in a string. | Write a python function to count the occurrence of a given character in a string. |
| 676 | train | same task as 173 | Write a function to remove everything except alphanumeric characters from the given string by using regex. | Write a function to remove everything except alphanumeric characters from a string. |
| 680 | train | same task as 567 | Write a python function to check whether a sequence of numbers has an increasing trend or not. | Write a function to check whether a specified list is sorted or not. |
| 687 | eval | same task as 498 | Write a function to find the greatest common divisor (gcd) of two integers by using recursion. | Write a python function to find gcd of two positive integers. |
| 708 | train | same task as 118 | Write a python function to convert a string to a list. | Write a function to convert a string to a list of strings split on the space character. |
| 727 | train | same task as 173 | Write a function to remove all characters except letters and numbers using regex | Write a function to remove everything except alphanumeric characters from a string. |
| 729 | train | same task as 728 | Write a function to add two lists using map and lambda function. | Write a function takes as input two lists [a_1,...,a_n], [b_1,...,b_n] and returns [a_1+b_1,...,a_n+b_n]. |
| 733 | train | same task as 195 | Write a function to find the index of the first occurrence of a given number in a sorted array. | Write a python function to find the first position of an element in a sorted array. |
| 756 | train | the sanitized version is a copy of 434, and the original ('zero or one b') only asks whether there is an 'a' | Write a function that matches a string that has an a followed by zero or one 'b'. |  |
| 768 | eval | same task as 406 | Write a python function to check for odd parity of a given number. | Write a python function to find whether the parity of a given number is odd. |
| 771 | train | same task as 175 | Write a function to check if the given expression is balanced or not. | Write a function to verify validity of a string of parentheses. |
| 779 | train | same task as 758 | Write a function to count the number of unique lists within a list. | Write a function to count lists within a list. The function should return a dictionary where every list is converted to a tuple and the value of such tuple is the number of its occurencies in the original list. |
| 815 | train | another copy of 71 once 'without using any sorting algorithm' is removed | Write a function to sort the given array without using any sorting algorithm. the given array consists of only 0, 1, and 2. |  |
| 824 | train | same task as 554 | Write a python function to remove even numbers from a given list. | Write a python function which takes a list of integers and only returns the odd ones. |
| 841 | train | same task as 296 | Write a function to count the number of inversions in the given array. | Write a python function to count inversions in an array. |
| 842 | train | same task as 29 | Write a function to find the number which occurs for odd number of times in the given array. | Write a python function to find the element occurring odd number of times. |
| 850 | train | same task as 677 | Write a function to check if a triangle of positive area is possible with the given angles. | Write a function to check if a triangle with the three given positive angles, in degrees, is valid or not. |
| 872 | train | same task as 216 | Write a function to check if a nested list is a subset of another nested list. | Write a function to check if a nested list is a subset of another nested list. |
| 879 | train | same task as 794 | Write a function that matches a string that has an 'a' followed by anything, ending in 'b' by using regex. | Write a function to check whether a string contains an 'a' followed by anything and ends in 'b'. |
| 896 | train | same task as 487 | Write a function to sort a list in increasing order by the last element in each tuple from a given list of non-empty tuples. | Write a function to sort a list of tuples in increasing order by the last element in each tuple. |
| 917 | train | same task as 482, which is in eval | Write a function to find the sequences of one upper case letter followed by lower case letters. | Write a function to check whether the given string contains an upper case letter followed by a lower case letter. |
| 922 | train | same task as 415 | Write a function to find a pair with the highest product from a given array of integers. | Write a python function to find a pair with highest product from a given array of integers. |
| 929 | train | same task as 250 | Write a function to count repeated items of a tuple. | Write a python function that takes in a tuple and an element and counts the occcurences of the element in the tuple. |
| 930 | train | same task as 719 | Write a function that matches a string that has an a followed by zero or more b's by using regex. | Write a function to check whether a string contains an 'a' followed by zero or more 'b's. |
| 931 | eval | same task as 504 | Write a function to calculate the sum of series 1³+2³+3³+….+n³. | Write a python function to find the cube sum of first n natural numbers. |
| 956 | train | same task as 647 | Write a function to split the given string at uppercase letters by using regex. | Write a function to split a string at uppercase letters. |
| 965 | train | same task as 933 | Write a function to convert camel case string to snake case string. | Write a function to convert camel case string to snake case string. |

## Remaining gaps

Draft fixes for these are in `gap_fixes_review.md`.

Base Qwen solves these at least 5 of 10 times more often with tests than without. A gap only means that a person should look.

| Problem | Set | Without tests | With tests | v1 (without, with) | Description now | First test |
|---|---|---|---|---|---|---|
| 327 | eval | 1 | 10 | 0, 9 | Write a function to print check if the triangle is isosceles or not. | `check_isosceles(6,8,12)==False` |
| 957 | eval | 0 | 9 | 0, 3 | Write a python function to get the position of rightmost set bit. | `get_First_Set_Bit_Pos(12) == 3` |
| 553 | eval | 0 | 5 | 0, 8 | Write a function to convert the given tuple to a floating-point number. | `abs(tuple_to_float((4, 56)) - 4.56) < 1e-6` |
| 265 | train | 0 | 10 | 3, 9 | Write a function that takes in a list and an integer n and splits a list for every nth element, returning a list of the resulting lists. | `list_split(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n'],3)==[['a', 'd', 'g', 'j',...` |
| 307 | train | 0 | 10 | 0, 5 | Write a function to get a colon of a tuple. | `colon_tuplex(("HELLO", 5, [], True) ,2,50)==("HELLO", 5, [50], True)` |
| 376 | train | 0 | 10 | 0, 4 | Write a function to remove tuple elements that occur more than once and replace the duplicates with some custom value. | `remove_replica((1, 1, 4, 4, 4, 5, 5, 6, 7, 7)) == (1, 'MSP', 4, 'MSP', 'MSP', 5, 'MSP', 6, 7, 'MSP')` |
| 475 | train | 0 | 10 | 3, 10 | Write a function to sort a dictionary by value. | `sort_counter({'Math':81, 'Physics':83, 'Chemistry':87})==[('Chemistry', 87), ('Physics', 83), ('Math', 81)]` |
| 857 | train | 0 | 10 | 0, 8 | Write a function to list out the list of given strings individually. | `listify_list(['Red', 'Blue', 'Black', 'White', 'Pink'])==[['R', 'e', 'd'], ['B', 'l', 'u', 'e'], ['B', 'l',...` |
| 865 | train | 0 | 10 | 0, 9 | Write a function to print n-times a list. | `ntimes_list([1, 2, 3, 4, 5, 6, 7],3)==[3, 6, 9, 12, 15, 18, 21]` |
| 81 | train | 0 | 9 | 0, 9 | Write a function to zip the two given tuples. | `zip_tuples((7, 8, 4, 5, 9, 10),(1, 5, 6) ) == [(7, 1), (8, 5), (4, 6), (5, 1), (9, 5), (10, 6)]` |
| 102 | train | 0 | 9 | 0, 9 | Write a function to convert a snake case string to camel case string. | `snake_to_camel('python_program')=='PythonProgram'` |
| 132 | train | 0 | 9 | 0, 8 | Write a function to convert a tuple to a string. | `tup_string(('e', 'x', 'e', 'r', 'c', 'i', 's', 'e', 's'))==("exercises")` |
| 299 | train | 0 | 9 | 0, 9 | Write a function to calculate the maximum aggregate from the list of tuples. | `max_aggregate([('Juan Whelan',90),('Sabah Colley',88),('Peter Nichols',7),('Juan Whelan',122),('Sabah Colle...` |
| 305 | train | 0 | 9 | 0, 6 | Write a function to return two words from a list of words starting with letter 'p'. | `start_withp(["Python PHP", "Java JavaScript", "c c++"])==('Python', 'PHP')` |
| 321 | train | 0 | 9 | 0, 6 | Write a function to find the demlo number for the given number. | `find_demlo("111111") == '12345654321'` |
| 324 | train | 0 | 9 | 0, 10 | Write a function to extract the sum of alternate chains of tuples. | `sum_of_alternates((5, 6, 3, 6, 10, 34)) == (46, 18)` |
| 326 | train | 0 | 9 | 0, 9 | Write a function to get the word with most number of occurrences in the given strings list. | `most_occurrences(["UTS is best for RTF", "RTF love UTS", "UTS is best"] ) == 'UTS'` |
| 370 | train | 0 | 9 | 0, 6 | Write a function to sort a tuple by its float element. | `float_sort([('item1', '12.20'), ('item2', '15.10'), ('item3', '24.5')])==[('item3', '24.5'), ('item2', '15....` |
| 630 | train | 0 | 9 | 0, 8 | Write a function to extract all the adjacent coordinates of the given coordinate tuple. | `get_coordinates((3, 4)) == [[2, 3], [2, 4], [2, 5], [3, 3], [3, 4], [3, 5], [4, 3], [4, 4], [4, 5]]` |
| 660 | train | 0 | 9 | 0, 8 | Write a python function to choose points from two ranges such that no point lies in both the ranges. | `find_Points(5,10,1,5) == (1,10)` |
| 679 | train | 0 | 9 | 0, 8 | Write a function to access dictionary key’s element by index. | `access_key({'physics': 80, 'math': 90, 'chemistry': 86},0)== 'physics'` |
| 812 | train | 0 | 9 | 0, 8 | Write a function to abbreviate 'road' as 'rd.' in a given string. | `road_rd("ravipadu Road")==('ravipadu Rd.')` |
| 215 | train | 0 | 8 | 0, 7 | Write a function to decode a run-length encoded given list. | `decode_list([[2, 1], 2, 3, [2, 4], 5,1])==[1,1,2,3,4,4,5,1]` |
| 259 | train | 0 | 8 | 0, 9 | Write a function to maximize the given two tuples. | `maximize_elements(((1, 3), (4, 5), (2, 9), (1, 10)), ((6, 7), (3, 9), (1, 1), (7, 3))) == ((6, 7), (4, 9), ...` |
| 380 | train | 0 | 8 | 0, 6 | Write a function to generate a two-dimensional array. | `multi_list(3,4)==[[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 4, 6]]` |
| 437 | train | 0 | 8 | 0, 8 | Write a function to remove odd characters in a string. | `remove_odd("python")==("yhn")` |
| 536 | train | 0 | 8 | 0, 7 | Write a function to select the nth items of a list. | `nth_items([1, 2, 3, 4, 5, 6, 7, 8, 9],2)==[1, 3, 5, 7, 9]` |
| 544 | train | 2 | 10 | 8, 8 | Write a function to flatten the tuple list to a string. | `flatten_tuple([('1', '4', '6'), ('5', '8'), ('2', '9'), ('1', '10')]) == '1 4 6 5 8 2 9 1 10'` |
| 627 | train | 0 | 8 | 6, 8 | Write a python function to find the smallest missing non-negative integer from a sorted list of non-negative integers. (reworded after this run) | `find_First_Missing([0,1,2,3]) == 4` |
| 650 | train | 0 | 8 | 0, 3 | Write a python function to check whether the given two arrays are equal or not. | `are_Equal([1,2,3], [3,2,1]) == True` |
| 652 | train | 0 | 8 | 0, 1 | Write a function to flatten the given tuple matrix into the tuple list with each tuple representing each column. | `matrix_to_list([[(4, 5), (7, 8)], [(10, 13), (18, 17)], [(0, 4), (10, 1)]]) == [(4, 7, 10, 18, 0, 10), (5, ...` |
| 939 | train | 1 | 9 | 0, 8 | Write a function to sort a list of dictionaries. | `sorted_models([{'make':'Nokia', 'model':216, 'color':'Black'}, {'make':'Mi Max', 'model':2, 'color':'Gold'}...` |
| 206 | train | 1 | 8 | 0, 9 | Write a function to perform the adjacent element concatenation in the given tuples. | `concatenate_elements(("DSP ", "IS ", "BEST ", "FOR ", "ALL ", "UTS")) == ('DSP IS ', 'IS BEST ', 'BEST FOR ...` |
| 249 | train | 1 | 8 | 3, 7 | Write a function to find the intersection of two arrays. | `intersection_array([1, 2, 3, 5, 7, 8, 9, 10],[1, 2, 4, 8, 9])==[1, 2, 8, 9]` |
| 289 | train | 0 | 7 | 0, 5 | Write a python function to calculate the number of odd days in a given year. | `odd_Days(100) == 5` |
| 341 | train | 2 | 9 | 7, 8 | Write a function to convert the given set into ordered tuples. | `set_to_tuple({1, 2, 3, 4, 5}) == (1, 2, 3, 4, 5)` |
| 361 | train | 3 | 10 | 10, 10 | Write a function to remove empty lists from a given list of lists. | `remove_empty([[], [], [], 'Red', 'Green', [1,2], 'Blue', [], []])==['Red', 'Green', [1, 2], 'Blue']` |
| 431 | train | 2 | 9 | 0, 6 | Write a function that takes two lists and returns true if they have at least one common element. | `common_element([1,2,3,4,5], [5,6,7,8,9])==True` |
| 572 | train | 0 | 7 | 1, 9 | Write a python function to remove duplicate numbers from a given number of lists. | `two_unique_nums([1,2,3,2,3,4,5]) == [1, 4, 5]` |
| 610 | train | 0 | 7 | 0, 5 | Write a python function which takes a list and returns a list with the same elements, but the k'th element removed. | `remove_kth_element([1,1,2,3,4,4,5,1],3)==[1, 1, 3, 4, 4, 5, 1]` |
| 694 | train | 1 | 8 | 0, 10 | Write a function to extract unique values from the given dictionary values. | `extract_unique({'msm' : [5, 6, 7, 8],'is' : [10, 11, 7, 5],'best' : [6, 12, 10, 8],'for' : [1, 2, 5]} ) == ...` |
| 783 | train | 0 | 7 | 1, 2 | Write a function to convert rgb color to hsv color. | `[round(x, 4) for x in rgb_to_hsv(255, 255, 255)] == [0, 0.0, 100.0]` |
| 810 | train | 0 | 7 | 0, 5 | Write a function to iterate over elements repeating each as many times as its count. | `count_variable(4,2,0,-2)==['p', 'p', 'p', 'p', 'q', 'q']` |
| 944 | train | 0 | 7 | 0, 6 | Write a function to separate and print the numbers and their position of a given string. | `num_position("there are 70 flats in this apartment")==10` |
| 951 | train | 0 | 7 | 0, 8 | Write a function to find the maximum of similar indices in two lists of tuples. | `max_similar_indices([(2, 4), (6, 7), (5, 1)],[(5, 4), (8, 10), (8, 14)]) == [(5, 4), (8, 10), (8, 14)]` |
| 73 | train | 0 | 6 | 0, 5 | Write a function to split the given string with multiple delimiters. | `multiple_split('Forces of the \ndarkness*are coming into the play.') == ['Forces of the ', 'darkness', 'are...` |
| 188 | train | 0 | 6 | 0, 8 | Write a python function to check whether the given number can be represented by product of two squares or not. | `prod_Square(25) == False` |
| 317 | train | 0 | 6 | 0, 4 | Write a function to reflect the modified run-length encoding from a list. | `modified_encode([1,1,2,3,4,4,5,1])==[[2, 1], 2, 3, [2, 4], 5, 1]` |
| 390 | train | 3 | 9 | 0, 6 | Write a function to apply a given format string to all of the elements in a list. | `add_string([1,2,3,4],'temp{0}')==['temp1', 'temp2', 'temp3', 'temp4']` |
| 413 | train | 4 | 10 | 3, 10 | Write a function to extract the nth element from a given list of tuples. | `extract_nth_element([('Greyson Fulton', 98, 99), ('Brady Kent', 97, 96), ('Wyatt Knott', 91, 94), ('Beau Tu...` |
| 464 | train | 4 | 10 | 5, 10 | Write a function to check if all values are same in a dictionary. | `check_value({'Cierra Vega': 12, 'Alden Cantrell': 12, 'Kierra Gentry': 12, 'Pierre Cox': 12},10)==False` |
| 503 | train | 3 | 9 | 3, 7 | Write a function to add consecutive numbers of a given list. | `add_consecutive_nums([1, 1, 3, 4, 4, 5, 6, 7])==[2, 4, 7, 8, 9, 11, 13]` |
| 626 | train | 3 | 9 | 0, 8 | Write a python function to find the area of the largest triangle that can be inscribed in a semicircle with a given radius. | `triangle_area(-1) == None` |
| 722 | train | 1 | 7 | 3, 8 | The input is given as - a dictionary with a student name as a key and a tuple of float (student_height, student_weight) as a value, - minimal height, - minimal weight. Write a function to filter students that have height and weight above the minimum. | `filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox...` |
| 881 | train | 1 | 7 | 0, 5 | Write a function to find the sum of first even and odd number of a given list. | `sum_even_odd([1,3,5,7,4,1,6,8])==5` |
| 26 | train | 0 | 5 | 0, 7 | Write a function to check if the given tuple list has all k elements. | `check_k_elements([(4, 4), (4, 4, 4), (4, 4), (4, 4, 4, 4), (4, )], 4) == True` |
| 42 | train | 4 | 9 | 6, 10 | Write a python function to find the sum of repeated elements in a given array. | `find_Sum([1,2,3,1,1,4,5,6]) == 3` |
| 107 | train | 0 | 5 | 0, 7 | Write a python function to count hexadecimal numbers for a given range. | `count_Hexadecimal(10,15) == 6` |
| 150 | train | 0 | 5 | 2, 4 | Write a python function to find whether the given number is present in the infinite sequence or not. | `does_Contain_B(1,7,3) == True` |
| 190 | train | 0 | 5 | 0, 3 | Write a python function to count the number of integral co-ordinates that lie inside a square. | `count_Intgral_Points(1,1,4,4) == 4` |
| 318 | train | 1 | 6 | 1, 7 | Write a python function to find the maximum volume of a cuboid with given sum of sides. | `max_volume(8) == 18` |
| 323 | train | 0 | 5 | 0, 6 | Write a function to re-arrange the given array in alternating positive and negative items. | `re_arrange([-5, -2, 5, 2, 4, 7, 1, 8, 0, -8]) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]` |
| 343 | train | 0 | 5 | 0, 6 | Write a function to calculate the number of digits and letters in a string. | `dig_let("python")==(6,0)` |
| 440 | train | 0 | 5 | 0, 3 | Write a function to find the first adverb and their positions in a given sentence. | `find_adverb_position("clearly!! we can see the sky")==(0, 7, 'clearly')` |
| 500 | train | 0 | 5 | 0, 7 | Write a function to concatenate all elements of the given list into a string. | `concatenate_elements(['hello','there','have','a','rocky','day'] ) == ' hello there have a rocky day'` |
| 581 | train | 0 | 5 | 9, 10 | Write a python function to find the surface area of a square pyramid with a given base edge and slant height. (reworded after this run) | `surface_Area(3,4) == 33` |
| 642 | train | 0 | 5 | 0, 3 | Write a function to remove similar rows from the given tuple matrix. | `remove_similar_row([[(4, 5), (3, 2)], [(2, 2), (4, 6)], [(3, 2), (4, 5)]] ) == {((2, 2), (4, 6)), ((3, 2), ...` |
| 767 | train | 2 | 7 | 6, 7 | Write a python function to count the number of pairs in a list of numbers whose sum is equal to 'sum'. (reworded after this run) | `get_pairs_count([1,1,1,1],2) == 6` |
| 780 | train | 4 | 9 | 0, 5 | Write a function to find the combinations of sums with tuples in the given tuple list. | `find_combinations([(2, 4), (6, 7), (5, 1), (6, 10)]) == [(8, 11), (7, 5), (8, 14), (11, 8), (12, 17), (11, ...` |
| 791 | train | 5 | 10 | 3, 8 | Write a function to remove tuples from the given tuple. | `remove_nested((1, 5, 7, (4, 6), 10)) == (1, 5, 7, 10)` |
| 867 | train | 0 | 5 | 0, 7 | Write a python function to add a minimum number such that the sum of array becomes even. | `min_Num([1,2,3,4,5,6,7,8,9]) == 1` |
