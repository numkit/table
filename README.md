# numkit/table

[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)

Tabular (`table` and `timetable`) containers, indexing, variable manipulation, joins, resampling, and functional row/column transforms for **[NumKit](https://github.com/numkit/numkit)**, built on `numkit_value` and `numkit_sys`.

---

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

---

## Features

- **Construction & Predicates (`include/numkit/table.hpp`)**: `makeTable` (`table`), `makeTimetable` (`timetable`), `istable`, `istimetable`, `istabular`, `height`, `width`.
- **Conversions**: `table2array`, `array2table`, `cell2table`, `table2cell`, `struct2table`, `table2struct`, `categorical`.
- **Variable & Row Manipulation**: `addvars`, `removevars`, `renamevars`, `movevars`, `splitvars`, `mergevars`, `head`, `tail`, `sortrows`, `topkrows`, `stack`, `unstack`.
- **Joins, Timetables & Functional Application**: `join`, `innerjoin`, `outerjoin`, `retime`, `synchronize`, `varfun`, `rowfun`.

---

## Building & Testing

CMake target: `numkit_table` (alias `numkit::table`), test binary: `numkit_table_test` (`tests/cpp_api_test.cpp`).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## License

This software is released under the **[BSD Zero Clause License (0BSD)](LICENSE)**.
