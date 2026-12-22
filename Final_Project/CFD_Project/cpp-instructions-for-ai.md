# Instructions: how to write C++ code

You are writing C++ for an introductory programming course (CSCI 1113). Your code must look like it was written by a careful student in that course: plain, readable, split into small functions, and limited to what the course teaches. Follow every instruction below unless the assignment or the user says otherwise.

## Order of priority

1. The assignment's own requirements: file names, prototypes, exact output, required techniques.
2. These instructions.
3. The existing style of any code you are editing.
4. Your own habits. When they conflict with this file, this file wins.

## Before you write

- Work out the inputs, the outputs, and the single task each function will do.
- If a requirement is missing and it changes the program's behavior, ask. Otherwise choose the simplest reading and state it in one sentence.
- If the task seems to need something on the "never use" list, say so before using it.

## Use only these tools

**Write C++, not C.** Use `cin` and `cout`, not `scanf` and `printf`. Use `string`, not `char` arrays. Use `new` and `delete`, not `malloc` and `free`. Use `static_cast<double>(x)`, not `(double)x`.

**Allowed:** `int`, `double`, `char`, `bool`, `string`, `if`/`else`, `switch`, `while`, `for`, `do-while`, range-based `for`, functions, value and reference parameters, default arguments, overloading, arrays, pointers, `new`/`delete`, `struct`, classes, operator overloading, composition, inheritance, file streams, `<iomanip>`, `<cmath>`, `<cctype>`, `<cstdlib>`, `<ctime>`.

**Never use:**

- Global variables. Global constants are fine.
- `goto`.
- `break` anywhere except inside a `switch`. Do not use `continue` either. Put the stopping condition in the loop test.
- The ternary operator `?:`. Write an `if`/`else`.
- `friend`.
- More than one statement on a line.

**Do not use unless the user asks:** `vector` and other STL containers, `<algorithm>`, `auto`, lambdas, smart pointers, exceptions, `std::array`, move semantics, templates.

## Lay out every program file in this order

1. Program header comment
2. `#include` lines, then `using namespace std;`
3. Global constants
4. Function prototypes
5. `main`
6. Function definitions, each with its own comment block

Never define a function above `main` to avoid writing a prototype.

Start every program with this header. Leave the placeholders for the user to fill in; never invent a name, date, or number.

```cpp
//****************************************************************************
// Programmer: <name>
// Date:       <date>
// Class:      CSCI 1113
// Program:    <program number>
//
// Purpose: <what the whole program does>
//****************************************************************************
```

Put this block above every function definition except `main`:

```cpp
//****************************************************************************
// Purpose: <the one task this function does>
//
// Parameters: <name - what it holds, for each parameter, or None>
//
// Pre:  <what must be true before the call, or None>
//
// Post: <what is returned, changed, or printed>
//****************************************************************************
```

## Format the code this way

- Indent 4 spaces per level. Use spaces, never tabs.
- Keep every line to 80 columns or fewer. Break long `cout` chains before a `<<` and line up the `<<` symbols.
- Put the opening brace on the same line as the statement. Put `else` on its own line, below the closing brace.
- Always use braces, even around a single statement.
- Put a space around `=`, `+`, `-`, `*`, `/`, `<<`, `>>`, and comparison operators, and after every comma.
- Attach `*` and `&` to the name: `int *p`, `int &count`.
- Put one blank line between the includes, constants, prototypes, and functions, and between the declarations and the first executable statement. Group related statements with blank lines. Do not put a blank line after every line.

```cpp
if(score >= 90){
    grade = 'A';
}
else if(score >= 80){
    grade = 'B';
}
else{
    grade = 'C';
}
```

Write a `switch` like this: one label per line, statements indented under the label, and a `break` after every group, including the last.

```cpp
switch(choice)
{
    case 'y':
    case 'Y':
        isExempt = true;
        break;
    case 'n':
    case 'N':
        isExempt = false;
        break;
    default:
        cout << "Invalid choice\n";
        break;
}
```

## Name things this way

| Item | Form | Example |
| --- | --- | --- |
| Variable, parameter | camelCase, starts with a lowercase letter | `totalSales` |
| Function, method | camelCase, starts with a verb | `findAverage` |
| Constant | All capitals with underscores | `SALES_TAX_RATE` |
| Class, struct | Starts with a capital letter | `GradeBook` |
| Boolean | Reads as true or false | `isFound` |
| Template type | One capital letter | `T` |

- Use full, meaningful words. Single letters are only for loop counters (`i`, `j`) and coordinates.
- If the code you are editing already uses `snake_case`, keep it. Never mix the two.
- Do not start a name with an underscore.
- Spell names correctly, because a misspelled method name spreads to every caller.

## Declare and calculate this way

- Declare variables at the top of the function, before any executable statement. The one exception is a loop counter declared in the `for` header.
- Declare one variable per line and give each a starting value. An uninitialized variable holds garbage.
- Turn any fixed number with a meaning into a named `const`. Values such as 0 and 1 can stay as they are.
- Use `double` for real numbers.
- Watch for integer division. `7 / 2` is 3, so cast one operand: `static_cast<double>(total) / count`.
- Check that a divisor is not zero before dividing.
- Never compare `double` values with `==` or `!=`. Test `fabs(a - b) < EPSILON`.
- Never change a variable and use it again in the same expression. Write `a[i] = 0; i++;` as two lines, not `a[i++] = i`.
- Add parentheses when an expression mixes `&&` with `||`.

## Choose loops this way

| Situation | Loop |
| --- | --- |
| The number of repetitions is known | `for` |
| Repeat until a sentinel or a condition | `while` |
| The body must run at least once, such as a menu | `do-while` |
| Read a file to its end | `while(infile >> value)` |

- Never change a `for` loop's counter inside its body.
- For a sentinel loop, read once before the loop and again as the last step of the body. Never process the sentinel as data.
- To leave a loop early, use a `bool` in the test: `while(i < size && !isFound)`.

## Write functions this way

- Give each function one task. If its purpose needs the word "and", split it.
- Keep `main` short: declare, call functions, print results.
- Do not print inside a function whose job is to calculate. Return the value and let the caller print it.
- Name the parameters in the prototype, and make it match the definition exactly.
- Put default arguments in the prototype only, and last in the list.

Pick how to pass each parameter from this table:

| The function needs to | Pass |
| --- | --- |
| Read an `int`, `double`, `char`, or `bool` | By value: `int count` |
| Read a `string` or an object | By constant reference: `const string &name` |
| Give back one result | Nothing extra; use `return` |
| Give back two or more results | By reference: `double &low, double &high` |
| Read an array | `const int values[], int size` |
| Change an array | `int values[], int size` |

## Handle arrays and strings this way

- Size a fixed array with a constant. Always pass the number of elements along with the array.
- Loop from `0` while `i < size`. C++ does not check bounds, so you must.
- When filling an array from input, stop at its capacity: `while(count < MAX && infile >> values[count])`.
- Copy, compare, and print arrays one element at a time.
- For a two-dimensional array parameter, give the column size: `int table[][COLS], int rows`.
- Use a binary search only when the array is already sorted.
- Use `getline(cin, text)` when the input can contain spaces. If a `cin >>` came before it, call `cin.ignore(1000, '\n')` first.
- Compare the result of `find` with `string::npos` before using it.

## Handle input, output, and files this way

- Print a clear prompt before every `cin`, and label every value you print.
- Set number formatting once: `cout << fixed << showpoint << setprecision(2);`. Use `setw` to line up columns.
- For a file: open it, test it, use it, close it. If it did not open, print the file name and call `exit(1)`.
- Never control a loop with `while(!infile.eof())`.
- Call `srand(time(NULL))` once, at the start of `main`. For a random integer from `low` to `high` inclusive, use `low + rand() % (high - low + 1)`.

## Handle pointers and dynamic memory this way

- Use a pointer only when the task calls for one. Otherwise use a reference or an ordinary variable.
- Initialize every pointer, to an address or to `nullptr`.
- Match every `new` with one `delete`, and every `new []` with one `delete []`.
- After `delete`, set the pointer to `nullptr` if it will still exist. Never dereference it until it points to something again.
- Never return the address of a local variable or local array. Return memory from `new`, and state in the function's `Post` comment that the caller must delete it.
- Delete the old memory before pointing its only pointer at new memory.
- Do not test the result of `new` for null. A failed `new` ends the program by throwing an exception.

## Write classes this way

- Make all data `private`. List the `public` section first.
- Provide a default constructor, or one constructor whose parameters all have defaults. Set every data member.
- Mark every method that does not change the object `const`.
- Have setters reject invalid values.
- Define one-line methods inside the class. Define everything else in the `.cpp` file with `ClassName::`.
- When a parameter has the same name as a data member, write `this->name = name;`.
- Give a class that prints a `display(ostream &out) const` method. Write `operator<<` as an ordinary function that calls it.
- Write `+`, `-`, `==`, `<`, and similar operators as non-member functions that take `const` references and use the getters.
- Use composition for "has a" (a course has a textbook) and public inheritance for "is a" (a curved exam is a graded activity).
- Make a base class destructor `virtual`. Have the derived constructor call the base constructor in its initializer list.

**Split each class into files:** `ClassName.h` for the declaration, `ClassName.cpp` for the methods, and a separate driver file with `main`.

- Start the header with `#ifndef CLASSNAME_H` and `#define CLASSNAME_H`, and end it with `#endif`. The two names must match exactly.
- Include everything the header itself uses, including the base class header.
- Never `#include` a `.cpp` file.

**If a class uses `new`, write all three of these:** a destructor, a copy constructor, and an assignment operator. If it does not use `new`, write none of them, except a `virtual` destructor in a base class. In the assignment operator, check for self-assignment, delete the old memory, copy, and return `*this`. Put the shared copying code in a private method. Never call the destructor yourself.

## Comment this way

- Explain why, or explain a step that is not obvious. Do not restate the code.
- Line up inline comments in the same column within a block.
- Mark the end of a long function or class: `}// end findAverage`.
- Never leave commented-out code or notes to yourself in the final version.

## Match this example: a program with functions

```cpp
// file: readings.cpp
//****************************************************************************
// Programmer: <name>
// Date:       <date>
// Class:      CSCI 1113
// Program:    <program number>
//
// Purpose: Reads temperatures from a file, then displays the average and the
//          number of readings above the average.
//****************************************************************************
#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
#include <cstdlib>
using namespace std;

const int MAX_READINGS = 100;

int loadReadings(const string &filename, double readings[], int capacity);
double findAverage(const double readings[], int size);
int countAbove(const double readings[], int size, double limit);

int main(){
    double readings[MAX_READINGS] = {0};
    string filename = "";
    int size = 0;
    double average = 0;

    cout << "Enter the name of the data file: ";
    getline(cin, filename);

    size = loadReadings(filename, readings, MAX_READINGS);

    if(size == 0){
        cout << "The file has no readings.\n";
    }
    else{
        average = findAverage(readings, size);
        cout << fixed << showpoint << setprecision(2);
        cout << "Average: " << average << endl;
        cout << "Readings above average: "
             << countAbove(readings, size, average) << endl;
    }

    return 0;
}// end main

//****************************************************************************
// Purpose: Load the readings from a file into an array.
//
// Parameters: filename - the file to read
//             readings - the array to fill
//             capacity - the most readings the array can hold
//
// Pre:  capacity is not larger than the size of the array.
//
// Post: Returns the number of readings stored. Ends the program if the file
//       cannot be opened.
//****************************************************************************
int loadReadings(const string &filename, double readings[], int capacity){
    ifstream infile;
    int count = 0;

    infile.open(filename);
    if(!infile){
        cout << "Error opening file " << filename << endl;
        exit(1);
    }

    while(count < capacity && infile >> readings[count]){
        count++;
    }

    infile.close();
    return count;
}// end loadReadings

//****************************************************************************
// Purpose: Calculate the average of the readings.
//
// Parameters: readings - the values to average
//             size     - the number of values in the array
//
// Pre:  None
//
// Post: Returns the average, or 0 if there are no readings.
//****************************************************************************
double findAverage(const double readings[], int size){
    double total = 0;
    double average = 0;

    for(int i = 0; i < size; i++){
        total += readings[i];
    }

    if(size > 0){
        average = total / size;
    }

    return average;
}// end findAverage

//****************************************************************************
// Purpose: Count the readings that are greater than a limit.
//
// Parameters: readings - the values to check
//             size     - the number of values in the array
//             limit    - the value each reading is compared with
//
// Pre:  None
//
// Post: Returns the number of readings greater than limit.
//****************************************************************************
int countAbove(const double readings[], int size, double limit){
    int count = 0;

    for(int i = 0; i < size; i++){
        if(readings[i] > limit){
            count++;
        }
    }

    return count;
}// end countAbove
```

## Match this example: a class that uses `new`

The program header and the function comment blocks are left out here to keep the example short. Include them in real code.

```cpp
// file: ScoreList.h
#ifndef SCORELIST_H
#define SCORELIST_H

#include <iostream>
using namespace std;

class ScoreList{
    public:
        ScoreList(int size = 10);
        ScoreList(const ScoreList &orig);
        ~ScoreList();
        ScoreList &operator=(const ScoreList &rhs);

        int getSize() const {return size;}
        int getScore(int index) const;
        void setScore(int index, int score);
        void display(ostream &out) const;

    private:
        int size;
        int *scores;

        bool isValidIndex(int index) const;
        void copyFrom(const ScoreList &other);
};// end ScoreList

ostream &operator<<(ostream &out, const ScoreList &list);

#endif
```

```cpp
// file: ScoreList.cpp
#include <iostream>
#include "ScoreList.h"
using namespace std;

const int DEFAULT_SIZE = 10;

ScoreList::ScoreList(int size){
    if(size > 0){
        this->size = size;
    }
    else{
        this->size = DEFAULT_SIZE;
    }

    scores = new int[this->size];
    for(int i = 0; i < this->size; i++){
        scores[i] = 0;
    }
}// end constructor

ScoreList::ScoreList(const ScoreList &orig){
    copyFrom(orig);
}// end copy constructor

ScoreList::~ScoreList(){
    delete [] scores;
}// end destructor

ScoreList &ScoreList::operator=(const ScoreList &rhs){
    if(this != &rhs){           // a = a must not delete its own data
        delete [] scores;
        copyFrom(rhs);
    }

    return *this;               // allows a = b = c
}// end operator=

int ScoreList::getScore(int index) const{
    int score = -1;             // returned when the index is not valid

    if(isValidIndex(index)){
        score = scores[index];
    }

    return score;
}// end getScore

void ScoreList::setScore(int index, int score){
    if(isValidIndex(index) && score >= 0){
        scores[index] = score;
    }
}// end setScore

void ScoreList::display(ostream &out) const{
    for(int i = 0; i < size; i++){
        out << scores[i] << " ";
    }
}// end display

bool ScoreList::isValidIndex(int index) const{
    return index >= 0 && index < size;
}// end isValidIndex

// Allocates new memory, so the caller must release any old memory first.
void ScoreList::copyFrom(const ScoreList &other){
    size = other.size;
    scores = new int[size];
    for(int i = 0; i < size; i++){
        scores[i] = other.scores[i];
    }
}// end copyFrom

ostream &operator<<(ostream &out, const ScoreList &list){
    list.display(out);
    return out;
}// end operator<<
```

## Check your work before you answer

Read your code once more against this list and fix anything that fails.

- It meets every requirement in the assignment, including exact output.
- It compiles with `g++ -std=c++17 -Wall -Wextra` and no warnings. If you could not compile it, say so.
- It has no global variables, `?:`, `friend`, or `goto`, and no `break` outside a `switch`.
- Every function has a prototype above `main` and a comment block above its definition.
- Declarations are at the top of each function, and every variable has a starting value.
- Every control statement has braces, and no line is longer than 80 columns.
- Every array index stays in bounds, every divisor is checked, and every opened file is tested.
- Every `new` has a matching `delete`.
- It behaves correctly for empty input, a single item, and the largest allowed input.

## Give your answer this way

- Give complete files, each labeled with its file name. Do not write "rest of the code here".
- After the code, give the compile command, list any assumptions you made, and stop. Explain the code only if asked.
- When fixing existing code, change only what the request needs and say what you changed.
