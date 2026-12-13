// Reaches the LibRaw fields that LibRaw's C API has no function for.
#include "libraw/libraw.h"

// Matches rawpy's `postprocess(half_size=True)` with its default parameters, which pass the
// gamma curve as (1 / 2.222, 4.5).
extern "C" void rclip_libraw_use_half_size(libraw_data_t *data) {
  data->params.half_size = 1;
  data->params.gamm[0] = 1.0 / 2.222;
  data->params.gamm[1] = 4.5;
}

// LibRaw keeps each TIFF image's orientation tag in dcraw's `flip` encoding, which this maps back to EXIF the way dcraw
// does. Unlike `sizes.flip`, which for some cameras describes how the sensor is mounted, it describes only that image.
// Returns 0 when the chosen preview is not a TIFF image LibRaw listed.
extern "C" int rclip_libraw_preview_exif_orientation(const libraw_data_t *data) {
  const libraw_thumbnail_t &preview = data->thumbnail;
  for (int i = 0; i < data->thumbs_list.thumbcount; i++) {
    const libraw_thumbnail_item_t &item = data->thumbs_list.thumblist[i];
    if (item.twidth == preview.twidth && item.theight == preview.theight && item.tlength == preview.tlength &&
        item.tflip < 8)
      return "12435867"[item.tflip] - '0';
  }
  return 0;
}
