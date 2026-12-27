// SPDX-License-Identifier: Apache-2.0
#pragma once

// The same bounded scalar pass runs on the AI core's local tensors and
// in the host contract test. The histogram starts at zero.
template<class T>
__aicore__ inline void GroupRoutes(T ids, T cursor, T ends, T rows, T inverse, uint32_t count)
{
    bool valid = true;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t e = uint32_t(ids.GetValue(i));
        if (e >= 256) {
            valid = false;
            e = 0;
            ids.SetValue(i, 0);
        }
        cursor.SetValue(e, cursor.GetValue(e)+1);
    }
    int32_t prefix = 0;
    for (uint32_t e = 0; e < 256; ++e) {
        int32_t length = cursor.GetValue(e);
        cursor.SetValue(e, prefix);
        prefix += length;
        // Only the low word can be nonzero in the little-endian INT64 list.
        ends.SetValue(2*e, prefix);
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t e = uint32_t(ids.GetValue(i));
        int32_t dst = cursor.GetValue(e);
        rows.SetValue(dst, int32_t(i/8));
        inverse.SetValue(i, valid ? dst : -1);
        cursor.SetValue(e, dst+1);
    }
}
