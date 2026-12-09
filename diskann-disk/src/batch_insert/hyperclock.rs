/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    ffi::c_void,
    ptr::{self, NonNull},
    sync::Arc,
};

use diskann::{ANNError, ANNResult};

use crate::{
    data_model::{AdHoc, CachedNode},
    search::provider::cached_disk_vertex_provider::RecordCache,
};

type Node = CachedNode<AdHoc<f32>>;

unsafe extern "C" {
    fn diskann_hyperclock_new(capacity: usize) -> *mut c_void;
    fn diskann_hyperclock_destroy(state: *mut c_void);
    fn diskann_hyperclock_occupancy(state: *const c_void) -> usize;
    fn diskann_hyperclock_lookup(
        state: *const c_void,
        id: u32,
        value: *mut *mut c_void,
    ) -> *mut c_void;
    fn diskann_hyperclock_release(state: *const c_void, handle: *mut c_void);
    fn diskann_hyperclock_admit(state: *const c_void, id: u32, value: *mut c_void);
}

#[no_mangle]
unsafe extern "C" fn diskann_hyperclock_drop_record(value: *mut c_void) {
    // SAFETY: Each value is a transferred Arc reference and is destroyed once.
    unsafe { drop(Arc::from_raw(value.cast::<Node>())) };
}

pub(super) struct HyperClock(NonNull<c_void>);

// SAFETY: RocksDB Cache supports concurrent operations and owns thread-safe records.
unsafe impl Send for HyperClock {}
// SAFETY: All state mutations occur via the concurrent RocksDB Cache API.
unsafe impl Sync for HyperClock {}

impl HyperClock {
    pub(super) fn new(capacity: usize) -> ANNResult<Self> {
        // SAFETY: The returned pointer is owned by this wrapper.
        let state = unsafe { diskann_hyperclock_new(capacity) };
        NonNull::new(state)
            .map(Self)
            .ok_or_else(|| ANNError::log_index_error("HyperClockCache creation failed"))
    }
}

impl RecordCache<AdHoc<f32>> for HyperClock {
    fn occupancy(&self) -> usize {
        // SAFETY: The cache is live throughout this borrow.
        unsafe { diskann_hyperclock_occupancy(self.0.as_ptr()) }
    }

    fn lookup(&self, id: u32) -> ANNResult<Option<Arc<Node>>> {
        let mut value = ptr::null_mut();
        // SAFETY: A successful lookup pins the value until the handle is released.
        unsafe {
            let handle = diskann_hyperclock_lookup(self.0.as_ptr(), id, &mut value);
            if handle.is_null() {
                return Ok(None);
            }
            let value = value.cast::<Node>();
            Arc::increment_strong_count(value);
            diskann_hyperclock_release(self.0.as_ptr(), handle);
            Ok(Some(Arc::from_raw(value)))
        }
    }

    fn admit(&self, id: u32, node: Node) -> ANNResult<()> {
        let value = Arc::into_raw(Arc::new(node)).cast_mut().cast();
        // SAFETY: The bridge takes ownership of this Arc reference even on rejection.
        unsafe { diskann_hyperclock_admit(self.0.as_ptr(), id, value) };
        Ok(())
    }
}

impl Drop for HyperClock {
    fn drop(&mut self) {
        // SAFETY: The cache has one owner, and all operations have completed.
        unsafe { diskann_hyperclock_destroy(self.0.as_ptr()) };
    }
}
