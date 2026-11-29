"""
Datos de las recetas que muestra el menu.

Cada receta tiene:
    nombre, dificultad, tiempo      -> se ven en la tarjeta de la lista
    porciones, ingredientes, materiales, pasos -> se ven en la pantalla interior de la receta

Los tiempos y las cantidades son aproximados: son versiones tipicas de cada platillo.
Para agregar una receta, copia uno de los bloques y cambia sus datos.
"""

RECETAS = [
    {
        "nombre": "Chilaquiles verdes",
        "dificultad": "Fácil",
        "tiempo": "30 minutos",
        "imagen": "assets/chilaquiles_verdes.jpg",
        "porciones": 3,
        "ingredientes": [
            "12 tortillas de maíz (de preferencia del día anterior)",
            "Aceite para freír",
            "500 g de tomates verdes",
            "2 chiles serranos",
            "1/4 de cebolla",
            "1 diente de ajo",
            "1 puñado de cilantro",
            "1 taza de caldo de pollo o agua",
            "Sal al gusto",
            "Crema, queso fresco y cebolla en aros para servir",
        ],
        "materiales": [
            "1 olla pequeña",
            "1 licuadora",
            "1 sartén grande",
            "Papel absorbente",
            "Cuchillo y tabla para picar",
        ],
        "pasos": [
            "Cuece los tomates y los chiles en agua durante 8 a 10 minutos, hasta que cambien de color.",
            "Licúa los tomates y chiles con la cebolla, el ajo, el cilantro, un poco de caldo y sal.",
            "Corta las tortillas en triángulos y fríelas en aceite caliente hasta que estén doradas. Escúrrelas sobre papel y sálalas.",
            "Cocina la salsa en una sartén con una cucharada de aceite durante 5 a 8 minutos.",
            "Agrega los totopos, mezcla durante un minuto para que queden crujientes y sirve de inmediato.",
            "Termina con crema, queso fresco desmenuzado y aros de cebolla.",
            "Haz terminado. Disfruta"
        ],
    },
    {
        "nombre": "Chilaquiles verdes suizos",
        "dificultad": "Fácil",
        "tiempo": "40 minutos",
        "imagen": "assets/chilaquiles_verdes_suizos.jpg",
        "porciones": 3,
        "ingredientes": [
            "12 tortillas de maíz",
            "Aceite para freír",
            "500 g de tomates verdes",
            "2 chiles serranos",
            "1/4 de cebolla",
            "1 diente de ajo",
            "1 puñado de cilantro",
            "1/2 taza de crema",
            "1 taza de pollo deshebrado (opcional)",
            "200 g de queso Chihuahua, Oaxaca o manchego",
            "Sal al gusto",
        ],
        "materiales": [
            "1 olla pequeña",
            "1 licuadora",
            "1 sartén grande",
            "1 refractario para horno",
            "Horno",
            "Papel absorbente",
        ],
        "pasos": [
            "Prepara la salsa verde como en los chilaquiles verdes y agrégale la crema al licuarla.",
            "Fríe los totopos hasta que estén dorados, escúrrelos y sálalos.",
            "Calienta la salsa en una sartén durante 5 minutos y mezcla con los totopos.",
            "Pasa todo a un refractario, agrega el pollo deshebrado y cubre con el queso.",
            "Gratina en el horno a 200 °C durante 5 a 8 minutos, hasta que el queso se derrita y se dore.",
            "Haz terminado. Disfruta"
        ],
    },
    {
        "nombre": "Chilaquiles verdes con rojo",
        "dificultad": "Fácil",
        "tiempo": "40 minutos",
        "imagen": "assets/chilaquiles_verdes_con_rojo.jpg",
        "porciones": 3,
        "ingredientes": [
            "12 tortillas de maíz",
            "Aceite para freír",
            "Para la salsa verde: 300 g de tomates verdes, 1 chile serrano, cilantro, 1/4 de cebolla",
            "Para la salsa roja: 3 jitomates, 2 chiles guajillo, 1 diente de ajo, 1/4 de cebolla",
            "Sal al gusto",
            "Crema, queso fresco y cebolla para servir",
        ],
        "materiales": [
            "2 ollas pequeñas",
            "1 licuadora",
            "2 sartenes",
            "Papel absorbente",
            "Cuchillo y tabla para picar",
        ],
        "pasos": [
            "Prepara la salsa verde: cuece los tomates con el chile, licúa con la cebolla y el cilantro, y sazona.",
            "Prepara la salsa roja: cuece los jitomates, remoja los chiles guajillo sin semillas y licúa con el ajo, la cebolla y sal.",
            "Fríe los totopos, escúrrelos y sálalos.",
            "Calienta cada salsa por separado en una sartén durante 5 minutos.",
            "Divide los totopos en dos partes: una con la salsa verde y otra con la roja, cada una en su mitad del plato.",
            "Sirve con crema, queso fresco y cebolla.",
            "Haz terminado. Disfruta"
        ],
    },
    {
        "nombre": "Huevos a la mexicana",
        "dificultad": "Fácil",
        "tiempo": "15 minutos",
        "imagen": "assets/huevos_a_la_mexicana.jpg",
        "porciones": 2,
        "ingredientes": [
            "4 huevos",
            "2 jitomates picados",
            "1/4 de cebolla picada",
            "1 o 2 chiles serranos picados",
            "1 cucharada de aceite",
            "Sal al gusto",
        ],
        "materiales": [
            "1 sartén",
            "1 tazón",
            "1 tenedor o batidor",
            "Cuchillo y tabla para picar",
        ],
        "pasos": [
            "Calienta el aceite en una sartén y acitrona la cebolla con el chile durante 2 minutos.",
            "Agrega el jitomate y cocina 3 minutos más, hasta que suelte su jugo.",
            "Bate los huevos con un poco de sal y viértelos en la sartén.",
            "Mueve de vez en cuando hasta que cuajen al punto que prefieras y sirve caliente.",
            "Disfruta"
        ],
    },
    {
        "nombre": "Sopa de tortilla",
        "dificultad": "Media",
        "tiempo": "45 minutos",
        "imagen": "assets/sopa_tortilla.jpg",
        "porciones": 4,
        "ingredientes": [
            "8 tortillas de maíz cortadas en tiras",
            "Aceite para freír",
            "4 jitomates",
            "1/4 de cebolla",
            "2 dientes de ajo",
            "1 o 2 chiles pasilla",
            "1 litro de caldo de pollo",
            "Sal al gusto",
            "Aguacate, queso fresco y crema para servir",
        ],
        "materiales": [
            "1 olla grande",
            "1 sartén",
            "1 licuadora",
            "Papel absorbente",
            "Cuchillo y tabla para picar",
        ],
        "pasos": [
            "Fríe las tiras de tortilla hasta que estén doradas y crujientes. Escúrrelas y resérvalas.",
            "Fríe los chiles pasilla unos segundos, sin que se quemen, y apártalos.",
            "Licúa los jitomates con la cebolla y el ajo.",
            "En una olla con un poco de aceite, cocina la salsa durante 8 minutos.",
            "Agrega el caldo de pollo, sal y deja hervir a fuego bajo durante 15 minutos.",
            "Sirve la sopa con las tiras de tortilla, el aguacate en cubos, el queso, la crema y el chile pasilla troceado.",
            "Haz terminado. Disfruta"
        ],
    },
    {
        "nombre": "Guacamole",
        "dificultad": "Fácil",
        "tiempo": "10 minutos",
        "imagen": "assets/guacamole.jpg",
        "porciones": 4,
        "ingredientes": [
            "3 aguacates maduros",
            "1/4 de cebolla picada",
            "1 chile serrano picado",
            "1 puñado de cilantro picado",
            "El jugo de 1 limón",
            "Sal al gusto",
            "1 jitomate picado (opcional)",
        ],
        "materiales": [
            "1 molcajete o tazón",
            "1 tenedor o machacador",
            "Cuchillo y tabla para picar",
        ],
        "pasos": [
            "Machaca los aguacates con un tenedor, dejando algunos trozos.",
            "Agrega la cebolla, el chile, el cilantro y el jitomate si lo usas.",
            "Añade el jugo de limón y la sal, y mezcla.",
            "Sirve de inmediato con totopos, para que no se oscurezca.",
            "Haz terminado. Disfruta"
        ],
    },
]