const queryCases = [
  {
    "key": "typewriter",
    "name": "Typewriter",
    "source": "Studio",
    "regions": [
      {
        "name": "Whole machine",
        "ref": "260",
        "note": "The housing, carriage and keyboard are selected together.",
        "views": [
          {
            "frame": "258",
            "prefix": "assets/queries/typewriter-4-258"
          },
          {
            "frame": "015",
            "prefix": "assets/queries/typewriter-4-015"
          },
          {
            "frame": "260",
            "prefix": "assets/queries/typewriter-4-260"
          }
        ]
      },
      {
        "name": "Type basket",
        "ref": "260",
        "note": "The curved bank of typebars sits above the rows of letter keys.",
        "views": [
          {
            "frame": "258",
            "prefix": "assets/queries/typewriter-5-258"
          },
          {
            "frame": "260",
            "prefix": "assets/queries/typewriter-5-260"
          }
        ]
      },
      {
        "name": "Single key",
        "ref": "260",
        "note": "A close crop shows the round key at the left edge of the keyboard.",
        "views": [
          {
            "frame": "258",
            "prefix": "assets/queries/typewriter-6-258"
          },
          {
            "frame": "260",
            "prefix": "assets/queries/typewriter-6-260"
          }
        ]
      }
    ]
  },
  {
    "key": "dozer",
    "name": "Toy dozer",
    "source": "Studio",
    "regions": [
      {
        "name": "Vehicle",
        "ref": "285",
        "note": "The selection follows the chassis, tracks and bucket.",
        "views": [
          {
            "frame": "277",
            "prefix": "assets/dozer-277-vehicle"
          },
          {
            "frame": "281",
            "prefix": "assets/dozer-281-vehicle"
          },
          {
            "frame": "285",
            "prefix": "assets/dozer-285-vehicle"
          }
        ]
      },
      {
        "name": "Rabbit",
        "ref": "281",
        "note": "The rabbit rides in the bucket. Change cameras to follow it from another angle.",
        "views": [
          {
            "frame": "277",
            "prefix": "assets/dozer-277-rabbit"
          },
          {
            "frame": "281",
            "prefix": "assets/dozer-281-rabbit"
          },
          {
            "frame": "285",
            "prefix": "assets/dozer-285-rabbit"
          }
        ]
      },
      {
        "name": "Ears",
        "ref": "281",
        "note": "A paired close-up shows both ears above the rabbit’s head.",
        "views": [
          {
            "frame": "277",
            "prefix": "assets/dozer-277-ears"
          },
          {
            "frame": "281",
            "prefix": "assets/dozer-281-ears"
          },
          {
            "frame": "285",
            "prefix": "assets/dozer-285-ears"
          }
        ]
      }
    ]
  },
  {
    "key": "book",
    "name": "Textbook",
    "source": "Studio",
    "regions": [
      {
        "name": "Book",
        "ref": "001",
        "note": "The book lies flat on a shelf. Its projected outline changes with the camera angle.",
        "views": [
          {
            "frame": "000",
            "prefix": "assets/queries/book-1-000"
          },
          {
            "frame": "127",
            "prefix": "assets/queries/book-1-127"
          },
          {
            "frame": "001",
            "prefix": "assets/queries/book-1-001"
          }
        ]
      },
      {
        "name": "Spine label",
        "ref": "001",
        "note": "The rectangular yellow label is selected within the blue spine.",
        "views": [
          {
            "frame": "000",
            "prefix": "assets/queries/book-3-000"
          },
          {
            "frame": "127",
            "prefix": "assets/queries/book-3-127"
          },
          {
            "frame": "001",
            "prefix": "assets/queries/book-3-001"
          }
        ]
      }
    ]
  },
  {
    "key": "planter",
    "name": "Planter",
    "source": "Studio",
    "regions": [
      {
        "name": "Potted plant",
        "ref": "341",
        "note": "The potted plant occupies the corner of the windowsill.",
        "views": [
          {
            "frame": "330",
            "prefix": "assets/queries/planter-7-330"
          },
          {
            "frame": "321",
            "prefix": "assets/queries/planter-7-321"
          },
          {
            "frame": "341",
            "prefix": "assets/queries/planter-7-341"
          }
        ]
      },
      {
        "name": "Figurine",
        "ref": "341",
        "note": "The striped figurine stands between the stems. The target view shows the figure and its base.",
        "views": [
          {
            "frame": "330",
            "prefix": "assets/queries/planter-8-330"
          },
          {
            "frame": "341",
            "prefix": "assets/queries/planter-8-341"
          }
        ]
      }
    ]
  },
  {
    "key": "fortress",
    "name": "Fortress",
    "source": "SPIn-NeRF · LLFF",
    "regions": [
      {
        "name": "Fortress",
        "ref": "IMG_1800",
        "note": "One reference view identifies the miniature fortress. Its silhouette carries across three views of the table.",
        "views": [
          {
            "frame": "IMG_1801",
            "prefix": "assets/queries/fortress-1-IMG_1801"
          },
          {
            "frame": "IMG_1821",
            "prefix": "assets/queries/fortress-1-IMG_1821"
          },
          {
            "frame": "IMG_1841",
            "prefix": "assets/queries/fortress-1-IMG_1841"
          }
        ]
      }
    ]
  },
  {
    "key": "flower",
    "name": "Flower",
    "source": "NVOS · LLFF",
    "regions": [
      {
        "name": "Flower head",
        "ref": "IMG_2983",
        "note": "Foreground and background scribbles in the reference photo identify the flower head in this target view.",
        "views": [
          {
            "frame": "IMG_2962",
            "prefix": "assets/queries/flower-1-IMG_2962"
          }
        ]
      }
    ]
  }
];
