/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    ffi::c_void,
    ptr::{self, NonNull},
    sync::Arc,
};

use diskann::{utils::VectorRepr, ANNError, ANNResult};

use crate::{
    data_model::{AdHoc, CachedNode},
    search::provider::cached_disk_vertex_provider::RecordCache,
};

type Node<T> = CachedNode<AdHoc<T>>;

unsafe extern "C" {
    fn diskann_hyperclock_new(
        capacity: usize,
        destroy: unsafe extern "C" fn(*mut c_void, *mut c_void),
    ) -> *mut c_void;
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

unsafe extern "C" fn drop_record<T: VectorRepr>(value: *mut c_void, _: *mut c_void) {
    // SAFETY: Each value is a transferred Arc reference and is destroyed once.
    unsafe { drop(Arc::from_raw(value.cast::<Node<T>>())) };
}

pub(super) struct HyperClock<T>(NonNull<c_void>, std::marker::PhantomData<T>);

// SAFETY: RocksDB Cache supports concurrent operations and owns thread-safe records.
unsafe impl<T: VectorRepr> Send for HyperClock<T> {}
// SAFETY: All state mutations occur via the concurrent RocksDB Cache API.
unsafe impl<T: VectorRepr> Sync for HyperClock<T> {}

impl<T: VectorRepr> HyperClock<T> {
    pub(super) fn new(capacity: usize) -> ANNResult<Self> {
        // SAFETY: The returned pointer is owned by this wrapper.
        let state = unsafe { diskann_hyperclock_new(capacity, drop_record::<T>) };
        NonNull::new(state)
            .map(|state| Self(state, std::marker::PhantomData))
            .ok_or_else(|| ANNError::log_index_error("HyperClockCache creation failed"))
    }
}

impl<T: VectorRepr> RecordCache<AdHoc<T>> for HyperClock<T> {
    fn occupancy(&self) -> usize {
        // SAFETY: The cache is live throughout this borrow.
        unsafe { diskann_hyperclock_occupancy(self.0.as_ptr()) }
    }

    fn lookup(&self, id: u32) -> ANNResult<Option<Arc<Node<T>>>> {
        let mut value = ptr::null_mut();
        // SAFETY: A successful lookup pins the value until the handle is released.
        unsafe {
            let handle = diskann_hyperclock_lookup(self.0.as_ptr(), id, &mut value);
            if handle.is_null() {
                return Ok(None);
            }
            let value = value.cast::<Node<T>>();
            Arc::increment_strong_count(value);
            diskann_hyperclock_release(self.0.as_ptr(), handle);
            Ok(Some(Arc::from_raw(value)))
        }
    }

    fn admit(&self, id: u32, node: Node<T>) -> ANNResult<()> {
        let value = Arc::into_raw(Arc::new(node)).cast_mut().cast();
        // SAFETY: The bridge takes ownership of this Arc reference even on rejection.
        unsafe { diskann_hyperclock_admit(self.0.as_ptr(), id, value) };
        Ok(())
    }
}

impl<T> Drop for HyperClock<T> {
    fn drop(&mut self) {
        // SAFETY: The cache has one owner, and all operations have completed.
        unsafe { diskann_hyperclock_destroy(self.0.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_native<T: VectorRepr + PartialEq>(values: Vec<T>) {
        let cache = HyperClock::<T>::new(128).unwrap();
        cache
            .admit(
                7,
                CachedNode {
                    vector: values.clone(),
                    adjacency_list: diskann::graph::AdjacencyList::new(),
                    associated_data: (),
                },
            )
            .unwrap();
        let held = cache.lookup(7).unwrap().unwrap();
        let weak = Arc::downgrade(&held);
        drop(cache);
        assert_eq!(held.vector, values);
        drop(held);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn native_records_outlive_cache_only_while_pinned() {
        check_native(vec![0u8, 255]);
        check_native(vec![-128i8, 127]);
        check_native(vec![-1.5f32, 1.25]);
        check_native(Vec::<i8>::new());
    }
}
