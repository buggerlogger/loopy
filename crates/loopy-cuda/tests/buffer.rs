#![cfg(feature = "cuda")]

use loopy_cuda::{CudaDevice, PinnedHostBuffer};

#[test]
fn pinned_storage_starts_initialized_and_validates_the_entire_range() {
    let mut pinned = PinnedHostBuffer::alloc(17).unwrap();
    assert!(pinned.as_slice().iter().all(|&b| b == 0));
    assert_eq!(pinned.write_pod(&[1u64, 2]).unwrap(), 16);
    assert_eq!(pinned.read_pod_vec::<u64>(2).unwrap(), [1, 2]);
    assert!(pinned.read_pod_vec::<u64>(usize::MAX).is_err());
    assert!(pinned.read_pod::<[u8; 18]>().is_err());
    assert!(pinned.write_pod(&[1u32; 5]).is_err());
    assert!(PinnedHostBuffer::alloc(usize::MAX).is_err());
}

#[test]
fn logical_bounds_exclude_device_alignment_padding() {
    let dev = CudaDevice::system_default().unwrap();
    let stream = dev.default_stream();
    let buf = dev.alloc_zeroed(5, None).unwrap();
    assert!(buf.view(4, 2).is_err());
    assert!(buf.view(0, 5).unwrap().slice(1, usize::MAX).is_err());
    assert!(buf.upload_async(stream, &[0; 6]).is_err());
    assert!(dev.ensure_staging_upload(&buf, &[0; 6]).is_err());
    assert!(buf.read_u32(stream, usize::MAX).is_err());
    assert!(buf.read_f32(stream, 2).is_err());
    assert!(dev.alloc_uninit(usize::MAX, None).is_err());
    dev.ensure_staging_upload(&buf, &[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(buf.read_pod::<[u8; 5]>(stream).unwrap(), [1, 2, 3, 4, 5]);
}
